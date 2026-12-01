//! One-use host capabilities for nested single-model inference.
//!
//! The plugin bridge mints a fresh request identity before its loopback call.
//! Only an identity registered here can bypass an automatic virtual override;
//! neither a JSON field nor an arbitrary HTTP header grants that authority.
use mesh_llm_events::logging::identifiers::RequestId;
use std::collections::HashSet;
use std::sync::{Mutex, OnceLock};

fn pending() -> &'static Mutex<HashSet<RequestId>> {
    static PENDING: OnceLock<Mutex<HashSet<RequestId>>> = OnceLock::new();
    PENDING.get_or_init(Mutex::default)
}

pub(super) struct SingleModelCapability(RequestId);

impl SingleModelCapability {
    pub(super) fn new() -> Self {
        let id = RequestId::new();
        pending().lock().unwrap().insert(id);
        Self(id)
    }

    pub(super) fn request_id(&self) -> RequestId {
        self.0
    }
}

impl Drop for SingleModelCapability {
    fn drop(&mut self) {
        pending().lock().unwrap().remove(&self.0);
    }
}

pub(super) fn consume(id: RequestId) -> bool {
    pending().lock().unwrap().remove(&id)
}

fn exclusive_gpu_callers() -> &'static Mutex<HashSet<RequestId>> {
    static CALLERS: OnceLock<Mutex<HashSet<RequestId>>> = OnceLock::new();
    CALLERS.get_or_init(Mutex::default)
}

/// Marks a nested loopback inference request as originating from a plugin that
/// currently holds an `exclusive_gpu` handoff lease, so local managed native or
/// exclusive-plugin targets fail fast instead of waiting 300 s behind the gate.
pub(super) struct ExclusiveGpuCallerGuard(RequestId);

impl ExclusiveGpuCallerGuard {
    pub(super) fn new(id: RequestId) -> Self {
        exclusive_gpu_callers()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id);
        Self(id)
    }

    pub(super) fn request_id(&self) -> RequestId {
        self.0
    }
}

impl Drop for ExclusiveGpuCallerGuard {
    fn drop(&mut self) {
        exclusive_gpu_callers()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&self.0);
    }
}

pub(super) fn is_exclusive_gpu_caller(id: RequestId) -> bool {
    exclusive_gpu_callers()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains(&id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arbitrary_identity_does_not_grant_override_bypass() {
        assert!(!consume(RequestId::new()));
        let capability = SingleModelCapability::new();
        assert!(consume(capability.request_id()));
        assert!(!consume(capability.request_id()));
    }

    #[test]
    fn abandoned_nested_call_revokes_its_capability() {
        let capability = SingleModelCapability::new();
        let id = capability.request_id();
        drop(capability);
        assert!(!consume(id));
    }

    #[test]
    fn exclusive_gpu_caller_guard_marks_request_until_drop() {
        let id = RequestId::new();
        assert!(!is_exclusive_gpu_caller(id));
        let guard = ExclusiveGpuCallerGuard::new(id);
        assert!(is_exclusive_gpu_caller(guard.request_id()));
        assert!(is_exclusive_gpu_caller(id));
        drop(guard);
        assert!(!is_exclusive_gpu_caller(id));
    }
}
