# Decision Models

Answer multiple typed, closed-set questions about a piece of text — categorical choices, binary yes/no gates, and ordinal scales — and get calibrated probability distributions without generating text.

```java
try (var model = GliclassDecisionModel.builder().build()) {
    ChoiceAnswer team = model.decide(
            "Our EU VAT invoice #8841 charged 21% despite our valid reverse-charge VAT ID.",
            ChoiceQuestion.of("Which team should handle this ticket?", "billing", "technical_support", "security"));
    System.out.printf("%s (%.2f)%n", team.choice(), team.confidence());
}
```

## Multi-question requests

Bundle any mix of `ChoiceQuestion`, `YesNoQuestion`, and `ScaleQuestion` in a single `DecisionRequest`. Answers are returned in insertion order and accessed through typed getters:

```java
try (DecisionModel model = GliclassDecisionModel.builder().build()) {
    DecisionRequest request = DecisionRequest.builder(ticket)
            .instructions("Follow the enterprise support triage rubric.")
            .question("team", ChoiceQuestion.builder("Which team should handle this ticket?")
                    .option("billing", "Payments, invoices, VAT/taxes, refunds, charges")
                    .option("technical_support", "Product bugs, API errors, outages, SDK issues")
                    .option("security", "Account compromise, leaked API keys, vulnerabilities")
                    .build())
            .question("refund", YesNoQuestion.builder("Is the customer requesting a refund?")
                    .yesWhen("Explicitly asks for money back, credit, or charge reversal")
                    .noWhen("Only asking about features, bugs, or pricing")
                    .build())
            .question("urgency", ScaleQuestion.builder("How urgent is this support ticket?")
                    .level("low", "General question or cosmetic issue")
                    .level("medium", "Minor inconvenience with a workaround")
                    .level("high", "Workflow blocked for a team or paid customer")
                    .level("critical", "Production outage, data loss, or security incident")
                    .build())
            .build();

    Decisions result = model.decide(request);
    ChoiceAnswer team = result.choice("team");
    YesNoAnswer refund = result.yesNo("refund");
    ScaleAnswer urgency = result.scale("urgency");
}
```

!!! tip "Preserve option and question order"
    Use `ChoiceQuestion.builder(...)`, `ScaleQuestion.builder(...)`, and `DecisionRequest.builder(...)` instead of `Map.of(...)`, which randomizes iteration order.

## Model

| Preset | Repository | Size | License | Context |
| --- | --- | ---: | --- | ---: |
| `GliclassDecisionModel.edge()` (default) | [`inference4j/gliclass-v4-edge`](https://huggingface.co/inference4j/gliclass-v4-edge) | ~617 MiB (dynamic int8) | Apache-2.0 | 2,048 tokens |

Each question runs in its own unpadded forward pass (`batch = 1`) formatted as `[CLS] <<LABEL>> label_1 <<LABEL>> label_2 ... <<SEP>> prompt text [SEP]`, avoiding activation-quantization drift between questions. User-supplied text and label descriptions are tokenized without `added_tokens` so literal markers (`<<LABEL>>`, `<<SEP>>`, `<<EXAMPLE>>`) cannot forge extra labels.

## Builder options

| Option | Default | Description |
| --- | --- | --- |
| `modelId(String)` | `inference4j/gliclass-v4-edge` | Hugging Face repository ID or custom identifier |
| `modelSource(ModelSource)` | `HuggingFaceModelSource` | Where to load `model.onnx` and `tokenizer.json` from |
| `sessionOptions(SessionConfigurer)` | default | Customizes ONNX Runtime session options |
| `maxLength(int)` | `2048` | Maximum sequence length including labels, prompt, text, and special tokens (minimum `8`) |
| `truncation(TruncationPolicy)` | `TRUNCATE` | Policy when input exceeds `maxLength`. Truncates only the tail of the input text; label/prompt overflow leaving fewer than one token for the text always throws `InputTooLongException` |
| `yesNoThreshold(float)` | `0.5` | Probability threshold for `YesNoAnswer.value()` (must be in `[0, 1]`) |

## Calibration and limitations

- The model is strongest on English text and supports up to 2,048 tokens per question.
- Calibrated probabilities can drift on domains far from the training distribution. Treat outputs used for safety, moderation, legal, or medical decisions as signals for review rather than final verdicts.
- For simple zero-shot label classification where NLI framing works better or a smaller/different model is preferred, see [Zero-Shot Text Classification](zero-shot-text-classification.md).
