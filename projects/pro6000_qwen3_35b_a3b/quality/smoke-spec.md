# Quality smoke specification

- API: `/v1/models` returns the expected served ID; chat completion returns non-empty text with no server errors.
- Reasoning: a fixed arithmetic prompt returns a parsed answer and response terminates cleanly.
- Tool calling: one constrained weather lookup request emits a Qwen4 tool call with correct tool name and JSON arguments; execute no external side effect.
- Multimodal: if image path is loaded in recipe, serve a fixed local image and verify a non-empty response. Do not fetch remote media during test.
- Record request JSON, response, status, timings and model/image identity in each run folder.
- This is a smoke gate, not a broad quality benchmark; quality/SLA thresholds require task-owner specification.
