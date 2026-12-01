//! Tracks which plugins currently hold an active `exclusive_gpu` handoff lease
//! so nested `PluginContext::infer` callbacks from those plugins can fail fast
//! instead of waiting 300 s behind the write gate they indirectly hold.
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

#[derive(Clone, Default)]
pub(crate) struct ExclusiveGpuHolders {
    active: Arc<Mutex<BTreeMap<String, usize>>>,
}

pub(crate) struct ExclusiveGpuHolderGuard {
    active: Arc<Mutex<BTreeMap<String, usize>>>,
    plugin_name: String,
}

impl ExclusiveGpuHolders {
    pub(crate) fn enter(&self, plugin_name: &str) -> ExclusiveGpuHolderGuard {
        let mut guard = self.active.lock().unwrap_or_else(|e| e.into_inner());
        *guard.entry(plugin_name.to_owned()).or_insert(0) += 1;
        ExclusiveGpuHolderGuard {
            active: self.active.clone(),
            plugin_name: plugin_name.to_owned(),
        }
    }

    pub(crate) fn is_holding(&self, plugin_name: &str) -> bool {
        self.active
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(plugin_name)
            .copied()
            .unwrap_or(0)
            > 0
    }
}

impl Drop for ExclusiveGpuHolderGuard {
    fn drop(&mut self) {
        let mut guard = self.active.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(count) = guard.get_mut(&self.plugin_name) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                guard.remove(&self.plugin_name);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guard_tracks_nested_entries_and_clears_on_drop() {
        let holders = ExclusiveGpuHolders::default();
        assert!(!holders.is_holding("layerstream"));

        let g1 = holders.enter("layerstream");
        assert!(holders.is_holding("layerstream"));
        assert!(!holders.is_holding("other"));

        let g2 = holders.enter("layerstream");
        drop(g1);
        assert!(holders.is_holding("layerstream"));

        drop(g2);
        assert!(!holders.is_holding("layerstream"));
    }
}
