/*
 * Copyright 2026 the original author or authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package io.github.inference4j.langchain4j;

import dev.langchain4j.agent.tool.ToolExecutionRequest;
import dev.langchain4j.data.message.AiMessage;
import dev.langchain4j.data.message.AudioContent;
import dev.langchain4j.data.message.CustomMessage;
import dev.langchain4j.data.message.ImageContent;
import dev.langchain4j.data.message.PdfFileContent;
import dev.langchain4j.data.message.SystemMessage;
import dev.langchain4j.data.message.TextContent;
import dev.langchain4j.data.message.ToolExecutionResultMessage;
import dev.langchain4j.data.message.UserMessage;
import dev.langchain4j.data.message.VideoContent;
import dev.langchain4j.exception.UnsupportedFeatureException;
import dev.langchain4j.model.decision.request.ContentsInput;
import dev.langchain4j.model.decision.request.DecisionInput;
import dev.langchain4j.model.decision.request.DecisionInputType;
import dev.langchain4j.model.decision.request.FieldsInput;
import dev.langchain4j.model.decision.request.MessagesInput;
import dev.langchain4j.model.decision.request.TextInput;
import org.junit.jupiter.api.Test;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

class DecisionInputsTest {

    @Test
    void textInputPassesThrough() {
        assertThat(DecisionInputs.toText(TextInput.from("Refund my order"))).isEqualTo("Refund my order");
    }

    @Test
    void contentsInputJoinsTextAndRejectsNonText() {
        ContentsInput input = ContentsInput.from(List.of(
                TextContent.from("line one"),
                TextContent.from("line two")));
        assertThat(DecisionInputs.toText(input)).isEqualTo("line one\nline two");

        assertThatThrownBy(() -> DecisionInputs.toText(ContentsInput.from(List.of(
                TextContent.from("ok"),
                ImageContent.from("https://example.com/a.png")))))
                .isInstanceOf(UnsupportedFeatureException.class)
                .hasMessageContaining("IMAGE");
        assertThatThrownBy(() -> DecisionInputs.toText(ContentsInput.from(List.of(
                AudioContent.from("https://example.com/a.wav")))))
                .isInstanceOf(UnsupportedFeatureException.class)
                .hasMessageContaining("AUDIO");
        assertThatThrownBy(() -> DecisionInputs.toText(ContentsInput.from(List.of(
                VideoContent.from("https://example.com/a.mp4")))))
                .isInstanceOf(UnsupportedFeatureException.class)
                .hasMessageContaining("VIDEO");
        assertThatThrownBy(() -> DecisionInputs.toText(ContentsInput.from(List.of(
                PdfFileContent.from("https://example.com/a.pdf")))))
                .isInstanceOf(UnsupportedFeatureException.class)
                .hasMessageContaining("PDF");
    }

    @Test
    void fieldsInputSerializesDeterministicJsonAndRejectsNonTextContent() {
        Map<String, Object> fields = new LinkedHashMap<>();
        fields.put("ticket", "Quote \"hi\"\nline\\2\t\u0001");
        fields.put("priority", 2);
        fields.put("vip", true);
        fields.put("empty", null);
        fields.put("tags", List.of("billing", "refund"));
        Map<String, Object> nested = new LinkedHashMap<>();
        nested.put("plan", "enterprise");
        fields.put("meta", nested);
        fields.put("note", TextContent.from("single note"));
        fields.put("notes", List.of(TextContent.from("a"), TextContent.from("b")));

        assertThat(DecisionInputs.toText(FieldsInput.from(fields)))
                .isEqualTo("{\"ticket\":\"Quote \\\"hi\\\"\\nline\\\\2\\t\\u0001\","
                        + "\"priority\":2,"
                        + "\"vip\":true,"
                        + "\"empty\":null,"
                        + "\"tags\":[\"billing\",\"refund\"],"
                        + "\"meta\":{\"plan\":\"enterprise\"},"
                        + "\"note\":\"single note\","
                        + "\"notes\":\"a\\nb\"}");

        assertThatThrownBy(() -> DecisionInputs.toText(FieldsInput.from(Map.of(
                "attachment", ImageContent.from("https://example.com/a.png")))))
                .isInstanceOf(UnsupportedFeatureException.class);
        assertThatThrownBy(() -> DecisionInputs.toText(FieldsInput.from(Map.of(
                "attachments", List.of(TextContent.from("ok"), ImageContent.from("https://example.com/a.png"))))))
                .isInstanceOf(UnsupportedFeatureException.class);
        assertThatThrownBy(() -> DecisionInputs.toText(FieldsInput.from(Map.of("bad", Double.NaN))))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("Non-finite");
        assertThatThrownBy(() -> DecisionInputs.toText(FieldsInput.from(Map.of("inf", Double.POSITIVE_INFINITY))))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("Non-finite");
    }

    @Test
    void messagesInputSerializesTranscriptSkipsEmptyAiAndRejectsUnsupported() {
        AiMessage toolCallMsg = AiMessage.from(ToolExecutionRequest.builder()
                .id("call-1")
                .name("lookupOrder")
                .arguments("{\"id\":42}")
                .build());
        ToolExecutionResultMessage errorResult = ToolExecutionResultMessage.builder()
                .id("call-1")
                .toolName("lookupOrder")
                .contents(List.of(TextContent.from("timeout")))
                .isError(true)
                .build();
        MessagesInput input = MessagesInput.from(List.of(
                SystemMessage.from("Be helpful"),
                UserMessage.from("Alice", "Where is order 42?"),
                AiMessage.from(""),
                toolCallMsg,
                errorResult,
                AiMessage.from("Retrying now")));

        assertThat(DecisionInputs.toText(input)).isEqualTo("["
                + "{\"role\":\"system\",\"text\":\"Be helpful\"},"
                + "{\"role\":\"user\",\"name\":\"Alice\",\"text\":\"Where is order 42?\"},"
                + "{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"call-1\",\"name\":\"lookupOrder\",\"arguments\":\"{\\\"id\\\":42}\"}]},"
                + "{\"role\":\"tool\",\"tool_call_id\":\"call-1\",\"name\":\"lookupOrder\",\"text\":\"timeout\",\"is_error\":true},"
                + "{\"role\":\"assistant\",\"text\":\"Retrying now\"}"
                + "]");

        assertThatThrownBy(() -> DecisionInputs.toText(MessagesInput.from(List.of(AiMessage.from("")))))
                .isInstanceOf(IllegalArgumentException.class);
        assertThatThrownBy(() -> DecisionInputs.toText(MessagesInput.from(List.of(
                CustomMessage.from(Map.of("k", "v"))))))
                .isInstanceOf(UnsupportedFeatureException.class)
                .hasMessageContaining("CustomMessage");
        assertThatThrownBy(() -> DecisionInputs.toText(MessagesInput.from(List.of(
                UserMessage.from(ImageContent.from("https://example.com/a.png"))))))
                .isInstanceOf(UnsupportedFeatureException.class)
                .hasMessageContaining("IMAGE");
    }

    @Test
    void unknownDecisionInputThrowsUnsupportedFeatureException() {
        DecisionInput custom = () -> DecisionInputType.TEXT;
        assertThatThrownBy(() -> DecisionInputs.toText(custom))
                .isInstanceOf(UnsupportedFeatureException.class);
    }
}
