# Decision model

`Inference4jDecisionModel` adapts any inference4j `DecisionModel` (such as `GliclassDecisionModel`) to
LangChain4j's `dev.langchain4j.model.decision.DecisionModel` interface, running entirely in-process on ONNX Runtime.

!!! note "Experimental API"
    LangChain4j marks `dev.langchain4j.model.decision.DecisionModel` as `@Experimental`. The adapter contract may
    change across LangChain4j minor releases.

## Requirements

| | Version |
|---|---|
| **LangChain4j** | `1.25.1` |
| **Default model** | `inference4j/gliclass-v4-edge` (dynamic int8, ~617 MiB, Apache-2.0) |

- `DecisionRequest.instructions()` is forwarded directly to the underlying `DecisionModel`.
- `modelName()` is `null` unless explicitly configured via `.modelName(...)`.

## Standalone usage

```java
import dev.langchain4j.model.decision.request.ChoiceQuestion;
import dev.langchain4j.model.decision.request.DecisionRequest;
import dev.langchain4j.model.decision.request.ScaleQuestion;
import dev.langchain4j.model.decision.request.YesNoQuestion;
import dev.langchain4j.model.decision.response.DecisionResponse;
import io.github.inference4j.langchain4j.Inference4jDecisionModel;
import io.github.inference4j.nlp.GliclassDecisionModel;

try (var model = Inference4jDecisionModel.builder()
        .decisionModel(GliclassDecisionModel.builder().build())
        .modelName("inference4j/gliclass-v4-edge")
        .build()) {

    DecisionResponse response = model.decide(DecisionRequest.builder()
            .instructions("Ignore greetings and email signatures.")
            .input("Two of the five cups arrived broken, I want my money back.")
            .question("team", ChoiceQuestion.builder()
                    .text("Which team should handle this ticket?")
                    .option("billing", "Invoices, refunds, charges")
                    .option("support", "Bugs, outages, account issues")
                    .build())
            .question("refund", YesNoQuestion.from("Is the customer asking for a refund?"))
            .question("severity", ScaleQuestion.builder()
                    .text("How severe is this issue?")
                    .level("low")
                    .level("medium")
                    .level("high")
                    .build())
            .build());

    String team = response.choice("team").value();
    double refundProb = response.yesNo("refund").probability();
    double severityMean = response.scale("severity").mean();
}
```

## Supported inputs

| LangChain4j input | Conversion |
|---|---|
| `TextInput` | Passed through directly |
| `ContentsInput` | `TextContent` items joined with `\n` |
| `FieldsInput` | Deterministic compact JSON object preserving field order |
| `MessagesInput` | Deterministic JSON transcript (`SystemMessage`, `UserMessage`, `AiMessage` with tool calls, `ToolExecutionResultMessage`) |

Non-text content (images, audio, video, PDFs) and `CustomMessage` throw `UnsupportedFeatureException`.

## Async execution

By default, `doDecideAsync` delegates to LangChain4j's `AsyncNotSupported` failed future rather than faking
asynchronous execution. Supply `.executor(Executor)` on the builder to offload calls onto your own pool.

## Lifecycle

Closing `Inference4jDecisionModel` closes the wrapped inference4j `DecisionModel`.
