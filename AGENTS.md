# Model development requirements

- Train production models for all valid game-rule combinations. Named rule profiles are evaluation cases, not a runtime whitelist.
- Features required by a model must be available for arbitrary dictionary-field and POS masks and both displayed-word/base-form settings.
- Evaluate held-out rule combinations and actual regular and Collide searches before claiming general performance.
- Deploy one explicitly configured model. Do not introduce fallback-model routing.
- Preserve the meaning of training features during serving. Changing their graph scope requires retraining and validation.

# UI
- use shadcn components and patterns, use its MCP server if needed.
- otherwise, generally try to use established ui solutions whilst not making it look generic but original for the project.
