//! Arbiter decision resolution and reducer escalation.

use crate::MOA_ERR_NO_USABLE_ANSWER;
use crate::arbiter;
use crate::config::GatewayConfig;
use crate::context;
use crate::normalize;
use crate::reducer::{self, hedged_reducer_call, reducer_candidates};
use crate::response::{
    chat_response, error_response, fallback_worker_response, tool_call_response,
    tool_proposal_response,
};
use crate::tool_guard::enforce_tool_call_contract;
use crate::turn::{DecisionResolution, ResolvedDecision};
use crate::worker::WorkerRole;

// ─── Decision resolution ─────────────────────────────────────────────

pub(crate) async fn resolve_decision(
    config: &GatewayConfig,
    request: DecisionResolution<'_>,
) -> ResolvedDecision {
    let DecisionResolution {
        session,
        decision,
        outputs,
        has_tools,
        selected_tool_names,
        forced_tool,
        allowed_tools,
    } = request;

    match decision {
        arbiter::Decision::Answer(text) => {
            let response_body = if let Some(tool) = forced_tool.filter(|_| has_tools) {
                tool_call_response(&tool.name, &tool.fallback_arguments)
            } else {
                chat_response(&text)
            };
            ResolvedDecision {
                response_body,
                reducer_used: false,
                reducer_attempts: 0,
                synthesized: false,
            }
        }
        arbiter::Decision::ToolCall { name, arguments } => {
            let response_body = if has_tools {
                tool_call_response(&name, &arguments)
            } else {
                error_response(
                    "MoA selected a tool call, but tools are disabled for this turn",
                    MOA_ERR_NO_USABLE_ANSWER,
                )
            };
            ResolvedDecision {
                response_body,
                reducer_used: false,
                reducer_attempts: 0,
                synthesized: false,
            }
        }
        arbiter::Decision::NeedsReducer { reason } => {
            tracing::info!("moa: reducer — {reason}");
            let candidates = reducer_candidates(config);
            let (messages, tools) = context::pack_for_reducer_selected(
                session,
                outputs,
                &reason,
                has_tools,
                selected_tool_names,
            );

            // Hedged ladder over the ordered candidates (see hedged_reducer_call).
            let hedge_result = hedged_reducer_call(
                &config.backends,
                candidates,
                messages,
                tools,
                config.reducer_timeout,
                config.hedge_delay,
                config.enable_thinking,
            )
            .await;

            let (attempts, chosen): (u32, Option<normalize::WorkerOutput>) = match hedge_result {
                Ok(reducer::HedgedReducerOk {
                    winner,
                    text,
                    attempts: spawned,
                }) => {
                    let mut reduced =
                        normalize::normalize_worker_output(&text, &winner, WorkerRole::Reducer, 0);
                    enforce_tool_call_contract(
                        &mut reduced,
                        allowed_tools,
                        session.tools(),
                        &winner,
                    );
                    (spawned, Some(reduced))
                }
                Err(reducer::HedgedReducerErr {
                    err: _,
                    attempts: spawned,
                }) => (spawned, None),
            };

            match chosen {
                Some(reduced) => match reduced.kind {
                    normalize::OutputKind::ToolProposal => ResolvedDecision {
                        // Emit `tool_calls` whenever `tool_name` is present so
                        // agent harnesses stay in their tool loop.
                        response_body: tool_proposal_response(&reduced, has_tools),
                        reducer_used: true,
                        reducer_attempts: attempts,
                        synthesized: false,
                    },
                    normalize::OutputKind::Uncertainty => {
                        let response_body = if let Some(tool) = forced_tool.filter(|_| has_tools) {
                            tool_call_response(&tool.name, &tool.fallback_arguments)
                        } else {
                            fallback_worker_response(outputs)
                        };
                        ResolvedDecision {
                            response_body,
                            reducer_used: true,
                            reducer_attempts: attempts,
                            synthesized: false,
                        }
                    }
                    _ => {
                        if let Some(tool) = forced_tool.filter(|_| has_tools) {
                            ResolvedDecision {
                                response_body: tool_call_response(
                                    &tool.name,
                                    &tool.fallback_arguments,
                                ),
                                reducer_used: true,
                                reducer_attempts: attempts,
                                synthesized: false,
                            }
                        } else {
                            ResolvedDecision {
                                response_body: chat_response(&reduced.payload),
                                reducer_used: true,
                                reducer_attempts: attempts,
                                synthesized: true,
                            }
                        }
                    }
                },
                None => {
                    tracing::warn!("moa: all reducer candidates failed, using best worker");
                    // reducer_used=false because the reducer did NOT produce
                    // the returned output; attempts still records how many
                    // reducer candidates were spawned.
                    let response_body = if let Some(tool) = forced_tool.filter(|_| has_tools) {
                        tool_call_response(&tool.name, &tool.fallback_arguments)
                    } else {
                        fallback_worker_response(outputs)
                    };
                    ResolvedDecision {
                        response_body,
                        reducer_used: false,
                        reducer_attempts: attempts,
                        synthesized: false,
                    }
                }
            }
        }
    }
}
