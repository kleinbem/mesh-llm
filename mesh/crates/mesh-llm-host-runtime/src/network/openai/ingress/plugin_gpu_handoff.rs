//! Exclusive GPU handoff acquisition before forwarding to an `exclusive_gpu` plugin.
use super::*;
use crate::plugin::exclusive_gpu_holders::ExclusiveGpuHolderGuard;
use crate::runtime::native_model_lifecycle::ExclusiveGpuHandoffLease;
use mesh_llm_events::logging::identifiers::RequestId;

/// Stable OpenAI error code returned with HTTP 503 when exclusive GPU handoff fails.
pub(in crate::network::openai) const HANDOFF_FAILED_CODE: &str = "plugin_gpu_handoff_failed";

/// Stable OpenAI error code returned with HTTP 503 when a nested `PluginContext::infer`
/// from an active `exclusive_gpu` plugin targets a local managed native model or another
/// `exclusive_gpu` plugin.
pub(in crate::network::openai) const HANDOFF_REENTRANT_CODE: &str = "plugin_gpu_handoff_reentrant";

pub(in crate::network::openai) struct PluginGpuHandoffLease {
    _lease: ExclusiveGpuHandoffLease,
    _holder: Option<ExclusiveGpuHolderGuard>,
}

pub(in crate::network::openai) enum PluginGpuHandoffError {
    ClientDisconnected,
    Failed(&'static str),
}

/// Acquire an exclusive GPU handoff lease when `plugin_name` opts into `exclusive_gpu`.
/// Races acquisition against downstream client disconnect so disconnected callers do
/// not evict native models or dial the plugin; any unload already accepted by the
/// control loop remains owned by its detached task until completion.
pub(in crate::network::openai) async fn acquire_for_plugin(
    node: &mesh::Node,
    tcp_stream: &ClientStream,
    plugin_name: &str,
    model_name: Option<&str>,
    request_id: RequestId,
) -> Result<Option<PluginGpuHandoffLease>, PluginGpuHandoffError> {
    if !node.plugin_exclusive_gpu_enabled(plugin_name).await {
        return Ok(None);
    }
    let Some(lifecycle) = node.native_model_lifecycle.get() else {
        return Ok(None);
    };
    if lifecycle.has_managed_models()
        && super::super::nested_inference::is_exclusive_gpu_caller(request_id)
    {
        tracing::warn!(
            plugin = %plugin_name,
            model = model_name.unwrap_or(""),
            "rejected re-entrant exclusive_gpu handoff from nested plugin inference"
        );
        return Err(PluginGpuHandoffError::Failed(HANDOFF_REENTRANT_CODE));
    }
    let lease =
        race_handoff_with_disconnect(lifecycle, tcp_stream, plugin_name, model_name).await?;
    let holder = if lifecycle.has_managed_models() {
        node.plugin_manager()
            .await
            .map(|plugins| plugins.enter_exclusive_gpu_handoff(plugin_name))
    } else {
        None
    };
    Ok(Some(PluginGpuHandoffLease {
        _lease: lease,
        _holder: holder,
    }))
}

async fn race_handoff_with_disconnect(
    lifecycle: &std::sync::Arc<crate::runtime::native_model_lifecycle::NativeModelLifecycle>,
    tcp_stream: &ClientStream,
    plugin_name: &str,
    model_name: Option<&str>,
) -> Result<ExclusiveGpuHandoffLease, PluginGpuHandoffError> {
    tokio::select! {
        biased;
        disconnected = tcp_stream.wait_for_response_disconnect() => {
            debug_assert!(disconnected);
            tracing::info!(
                plugin = %plugin_name,
                model = model_name.unwrap_or(""),
                "downstream client disconnected while waiting for exclusive_gpu handoff"
            );
            Err(PluginGpuHandoffError::ClientDisconnected)
        }
        result = lifecycle.acquire_exclusive_gpu_handoff() => {
            result.map_err(|error| {
                tracing::warn!(
                    plugin = %plugin_name,
                    model = model_name.unwrap_or(""),
                    %error,
                    "exclusive_gpu handoff failed before forwarding to plugin endpoint"
                );
                PluginGpuHandoffError::Failed(HANDOFF_FAILED_CODE)
            })
        }
    }
}

/// The handoff for a selected route; a route without a plugin provider takes none.
pub(in crate::network::openai) async fn acquire_for_route(
    node: &mesh::Node,
    tcp_stream: &ClientStream,
    provider: Option<&str>,
    model_name: Option<&str>,
    request_id: RequestId,
) -> Result<Option<PluginGpuHandoffLease>, PluginGpuHandoffError> {
    match provider {
        Some(plugin_name) => {
            acquire_for_plugin(node, tcp_stream, plugin_name, model_name, request_id).await
        }
        None => Ok(None),
    }
}

impl PluginGpuHandoffError {
    /// The outcome a route returns instead of dialing the plugin.
    pub(in crate::network::openai) fn into_outcome(self) -> proxy::RouteDispatchOutcome {
        match self {
            Self::ClientDisconnected => proxy::RouteDispatchOutcome::Dropped("client_disconnected"),
            Self::Failed(reason) => proxy::RouteDispatchOutcome::Failed(reason),
        }
    }
}

pub(in crate::network::openai) fn handoff_failure_code(
    outcome: &proxy::RouteDispatchOutcome,
) -> Option<&'static str> {
    match outcome {
        proxy::RouteDispatchOutcome::Failed(HANDOFF_FAILED_CODE) => Some(HANDOFF_FAILED_CODE),
        proxy::RouteDispatchOutcome::Failed(HANDOFF_REENTRANT_CODE) => Some(HANDOFF_REENTRANT_CODE),
        _ => None,
    }
}

/// HTTP 503 carrying a stable exclusive-GPU handoff error code.
pub(in crate::network::openai) async fn send_handoff_error(
    stream: ClientStream,
    model_name: &str,
    code: &str,
    observer: OpenAiRouteObserver<'_>,
) -> std::io::Result<()> {
    Box::pin(proxy::send_503_with_code_observed(
        stream,
        &format!("exclusive GPU handoff failed ({code}) for model '{model_name}'"),
        code,
        observer,
    ))
    .await
}
