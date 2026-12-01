//! Selective VRAM-aware LRU eviction and per-device pool scoping for `exclusive_gpu` handoff.
use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use tokio::sync::{OwnedMutexGuard, OwnedRwLockWriteGuard};

use super::{
    ExclusiveGpuHandoffLease, IntentSource, ModelIntent, NativeModelLifecycle, Residency,
    UnloadOptions, UnloadTarget,
};

/// Parameters for acquiring an `exclusive_gpu` handoff lease.
#[derive(Clone, Debug, Default)]
pub(crate) struct ExclusiveGpuHandoffRequest {
    /// Optional GPU device ID to scope eviction to; `None` overlaps every residency.
    pub(crate) device: Option<String>,
    /// Minimum free VRAM (bytes) the plugin needs. When `None`, every overlapping
    /// on-demand model is unloaded (the default full-handoff behavior).
    pub(crate) min_free_vram_bytes: Option<u64>,
    /// Currently available free VRAM (bytes) on the node or target device.
    pub(crate) current_free_vram_bytes: u64,
}

/// Mirror `RuntimeCapacityPool::overlaps`: node-wide (`None`) overlaps every pinned
/// device, while two distinct pinned devices remain independent.
pub(super) fn device_overlaps(
    residency_device: Option<&str>,
    request_device: Option<&str>,
) -> bool {
    match (residency_device, request_device) {
        (None, _) | (_, None) => true,
        (Some(a), Some(b)) => a == b,
    }
}

struct LockedCandidate {
    model: String,
    residency: Arc<Residency>,
    operation: OwnedMutexGuard<()>,
    gate: OwnedRwLockWriteGuard<()>,
    instance_id: Option<String>,
    idle_since: Instant,
    estimated_vram_bytes: u64,
}

fn select_models_to_evict(
    candidates: &[LockedCandidate],
    request: &ExclusiveGpuHandoffRequest,
) -> BTreeSet<String> {
    let Some(needed) = request.min_free_vram_bytes else {
        return candidates
            .iter()
            .filter(|c| c.instance_id.is_some())
            .map(|c| c.model.clone())
            .collect();
    };
    if request.current_free_vram_bytes >= needed {
        return BTreeSet::new();
    }
    let mut resident: Vec<&LockedCandidate> = candidates
        .iter()
        .filter(|c| c.instance_id.is_some())
        .collect();
    // Least-recently-used first, deterministic tie-break on model name.
    resident.sort_by(|a, b| a.idle_since.cmp(&b.idle_since).then(a.model.cmp(&b.model)));

    let mut evict = BTreeSet::new();
    let mut available = request.current_free_vram_bytes;
    for candidate in resident {
        if available >= needed {
            break;
        }
        evict.insert(candidate.model.clone());
        available = available.saturating_add(candidate.estimated_vram_bytes);
    }
    evict
}

async fn unload_locked_candidate(
    lifecycle: &Arc<NativeModelLifecycle>,
    model: String,
    residency: Arc<Residency>,
    operation: OwnedMutexGuard<()>,
    gate: OwnedRwLockWriteGuard<()>,
    instance_id: String,
) -> Result<OwnedRwLockWriteGuard<()>> {
    let (completion, result) = tokio::sync::oneshot::channel();
    let intent = ModelIntent::Unload {
        intent_id: None,
        canonical_model_ref: Some(model.clone()),
        target: UnloadTarget::Instance(instance_id.clone()),
        options: UnloadOptions {
            force: false,
            ..Default::default()
        },
        source: IntentSource::NativeLifecycle,
        completion: Some(completion),
    };
    lifecycle
        .intents
        .send(intent)
        .await
        .context("native model lifecycle unavailable for plugin GPU handoff")?;
    // Transfer ownership of operation + write gate to a detached task once the
    // control loop accepts the unload so timeout or cancellation keeps the gate
    // held until unload finishes and clears matching residency.
    let (done_tx, done_rx) = tokio::sync::oneshot::channel();
    tokio::spawn(async move {
        let _operation = operation;
        let outcome = match result.await {
            Err(_) => Err(anyhow::anyhow!(
                "native model unload interrupted during plugin GPU handoff"
            )),
            Ok(Ok(_)) => {
                let mut slot = residency.instance.lock().unwrap_or_else(|e| e.into_inner());
                if slot.as_ref().is_some_and(|(id, _, _)| id == &instance_id) {
                    *slot = None;
                }
                Ok(())
            }
            Ok(Err(unload_err)) => {
                let still_resident = residency
                    .instance
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .as_ref()
                    .is_some_and(|(id, _, _)| id == &instance_id);
                if still_resident {
                    Err(unload_err).with_context(|| {
                        format!(
                            "failed to unload native model '{model}' for exclusive_gpu plugin handoff"
                        )
                    })
                } else {
                    Ok(())
                }
            }
        };
        let _ = done_tx.send(outcome.map(|_| gate));
    });
    done_rx
        .await
        .context("native model unload task stopped during plugin GPU handoff")?
}

pub(super) async fn acquire_handoff_with_request(
    lifecycle: &Arc<NativeModelLifecycle>,
    request: &ExclusiveGpuHandoffRequest,
    timeout: Duration,
) -> Result<ExclusiveGpuHandoffLease> {
    tokio::time::timeout(timeout, async {
        // Acquire operation + write gates strictly in BTreeMap key order so no
        // lock-order cycle is possible.
        let mut locked = Vec::new();
        for (model, residency) in &lifecycle.models {
            if !device_overlaps(residency.device.as_deref(), request.device.as_deref()) {
                continue;
            }
            let operation = residency.operation.clone().lock_owned().await;
            let gate = lifecycle
                .acquire_gate_write(residency, "exclusive_gpu_handoff_write")
                .await;
            let instance_id = residency
                .instance
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .map(|(id, _, _)| id.clone());
            let idle_since = *residency
                .idle_since
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let estimated_vram_bytes = *residency
                .estimated_vram_bytes
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            locked.push(LockedCandidate {
                model: model.clone(),
                residency: residency.clone(),
                operation,
                gate,
                instance_id,
                idle_since,
                estimated_vram_bytes,
            });
        }

        let to_evict = select_models_to_evict(&locked, request);
        let mut held_gates = Vec::with_capacity(locked.len());
        for candidate in locked {
            if let Some(instance_id) = candidate.instance_id {
                if to_evict.contains(&candidate.model) {
                    let gate = unload_locked_candidate(
                        lifecycle,
                        candidate.model,
                        candidate.residency,
                        candidate.operation,
                        candidate.gate,
                        instance_id,
                    )
                    .await?;
                    held_gates.push(gate);
                } else {
                    // Kept resident under budget: release its write gate so warm
                    // requests to this utility model are not blocked.
                    drop(candidate.operation);
                    drop(candidate.gate);
                }
            } else {
                // Keep write gates on cold overlapping residencies so no new
                // native model loads and steals VRAM while the plugin runs.
                drop(candidate.operation);
                held_gates.push(candidate.gate);
            }
        }
        Ok(ExclusiveGpuHandoffLease { _gates: held_gates })
    })
    .await
    .context("exclusive GPU handoff wait timed out")?
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::RuntimeUnloadResponse;
    use crate::plugin::MeshConfig;
    use std::time::Duration;

    fn two_model_config(dev_a: Option<&str>, dev_b: Option<&str>) -> MeshConfig {
        let mut toml_cfg = String::new();
        for (name, dev) in [("model-a", dev_a), ("model-b", dev_b)] {
            toml_cfg.push_str(&format!(
                "[[models]]\nmodel = \"{name}\"\n[models.lifecycle]\nload = \"on_demand\"\nidle_timeout_secs = 300\nprefetch = false\n"
            ));
            if let Some(d) = dev {
                toml_cfg.push_str(&format!("[models.hardware]\ndevice = \"{d}\"\n"));
            }
        }
        toml::from_str(&toml_cfg).expect("valid test config")
    }

    #[tokio::test]
    async fn handoff_with_sufficient_free_vram_unloads_nothing_and_keeps_resident_readable() {
        let config = two_model_config(None, None);
        let (lifecycle, mut intents, _targets) = NativeModelLifecycle::test_service(&config);
        lifecycle.record_loaded("model-a", "rt-a", "model-a", 4101);
        lifecycle.record_vram_bytes("model-a", 4 * 1024 * 1024 * 1024);

        let req = ExclusiveGpuHandoffRequest {
            device: None,
            min_free_vram_bytes: Some(8 * 1024 * 1024 * 1024),
            current_free_vram_bytes: 12 * 1024 * 1024 * 1024,
        };
        let _lease = lifecycle
            .acquire_exclusive_gpu_handoff_for_request(&req)
            .await
            .expect("handoff should succeed without unloading");

        assert!(
            intents.try_recv().is_err(),
            "sufficient free VRAM must not emit any unload intent"
        );
        // Kept resident model-a stays readable concurrently while cold model-b is gated.
        let port_lease = tokio::time::timeout(Duration::from_secs(2), lifecycle.lease_port(4101))
            .await
            .expect("kept resident model must remain readable");
        assert!(matches!(port_lease, super::super::PortLease::Leased(_)));
    }

    #[tokio::test]
    async fn handoff_with_vram_budget_evicts_lru_first_and_keeps_recent_model_resident() {
        let config = two_model_config(None, None);
        let (lifecycle, mut intents, _targets) = NativeModelLifecycle::test_service(&config);
        lifecycle.record_loaded("model-a", "rt-a", "model-a", 4101);
        lifecycle.record_loaded("model-b", "rt-b", "model-b", 4102);
        lifecycle.record_vram_bytes("model-a", 10 * 1024 * 1024 * 1024);
        lifecycle.record_vram_bytes("model-b", 10 * 1024 * 1024 * 1024);
        // Make model-b older (LRU) than model-a.
        lifecycle.set_idle_since_for_test("model-b", Instant::now() - Duration::from_secs(120));
        lifecycle.set_idle_since_for_test("model-a", Instant::now() - Duration::from_secs(5));

        let req = ExclusiveGpuHandoffRequest {
            device: None,
            min_free_vram_bytes: Some(12 * 1024 * 1024 * 1024),
            current_free_vram_bytes: 4 * 1024 * 1024 * 1024,
        };
        let lc = lifecycle.clone();
        let acquire =
            tokio::spawn(async move { lc.acquire_exclusive_gpu_handoff_for_request(&req).await });

        let ModelIntent::Unload {
            target,
            completion: Some(completion),
            ..
        } = tokio::time::timeout(Duration::from_secs(5), intents.recv())
            .await
            .expect("LRU unload should arrive")
            .expect("channel open")
        else {
            panic!("expected unload intent");
        };
        assert_eq!(
            target,
            UnloadTarget::Instance("rt-b".into()),
            "older model-b must be evicted before recent model-a"
        );
        completion
            .send(Ok(RuntimeUnloadResponse {
                model: "model-b".into(),
                instance_id: "rt-b".into(),
                unloaded: true,
            }))
            .unwrap();

        let _lease = acquire.await.unwrap().expect("handoff should succeed");
        assert!(
            intents.try_recv().is_err(),
            "recent model-a must stay resident once budget is satisfied"
        );
    }

    #[tokio::test]
    async fn handoff_scoped_to_pinned_device_leaves_other_gpu_untouched() {
        let config = two_model_config(Some("gpu:0"), Some("gpu:1"));
        let (lifecycle, mut intents, _targets) = NativeModelLifecycle::test_service(&config);
        lifecycle.record_loaded("model-a", "rt-a", "model-a", 4101);
        lifecycle.record_loaded("model-b", "rt-b", "model-b", 4102);

        let req = ExclusiveGpuHandoffRequest {
            device: Some("gpu:1".into()),
            min_free_vram_bytes: None,
            current_free_vram_bytes: 0,
        };
        let lc = lifecycle.clone();
        let acquire =
            tokio::spawn(async move { lc.acquire_exclusive_gpu_handoff_for_request(&req).await });

        let ModelIntent::Unload {
            target,
            completion: Some(completion),
            ..
        } = tokio::time::timeout(Duration::from_secs(5), intents.recv())
            .await
            .expect("gpu:1 unload should arrive")
            .expect("channel open")
        else {
            panic!("expected unload intent");
        };
        assert_eq!(target, UnloadTarget::Instance("rt-b".into()));
        completion
            .send(Ok(RuntimeUnloadResponse {
                model: "model-b".into(),
                instance_id: "rt-b".into(),
                unloaded: true,
            }))
            .unwrap();

        let _lease = acquire.await.unwrap().expect("handoff should succeed");
        assert!(
            intents.try_recv().is_err(),
            "model-a pinned to gpu:0 must not be unloaded for a gpu:1 plugin"
        );
    }
}
