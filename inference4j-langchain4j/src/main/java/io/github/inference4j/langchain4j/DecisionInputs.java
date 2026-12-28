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
import dev.langchain4j.data.message.ChatMessage;
import dev.langchain4j.data.message.Content;
import dev.langchain4j.data.message.SystemMessage;
import dev.langchain4j.data.message.TextContent;
import dev.langchain4j.data.message.ToolExecutionResultMessage;
import dev.langchain4j.data.message.UserMessage;
import dev.langchain4j.exception.UnsupportedFeatureException;
import dev.langchain4j.model.decision.request.ContentsInput;
import dev.langchain4j.model.decision.request.DecisionInput;
import dev.langchain4j.model.decision.request.FieldsInput;
import dev.langchain4j.model.decision.request.MessagesInput;
import dev.langchain4j.model.decision.request.TextInput;

import java.util.ArrayList;
import java.util.Collection;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Converts LangChain4j {@link DecisionInput} values into deterministic text for text-only
 * {@link io.github.inference4j.nlp.DecisionModel} implementations without using
 * {@code dev.langchain4j.internal.*} helpers or external JSON libraries.
 */
final class DecisionInputs {

    private DecisionInputs() {
    }

    static String toText(DecisionInput input) {
        if (input instanceof TextInput textInput) {
            return textInput.text();
        }
        if (input instanceof ContentsInput contentsInput) {
            return joinTextContents(contentsInput.contents(), "ContentsInput");
        }
        if (input instanceof FieldsInput fieldsInput) {
            StringBuilder sb = new StringBuilder();
            writeJsonValue(sb, fieldsInput.fields());
            return sb.toString();
        }
        if (input instanceof MessagesInput messagesInput) {
            return messagesToJson(messagesInput.messages());
        }
        throw new UnsupportedFeatureException(
                "Inference4jDecisionModel does not support DecisionInput type: "
                        + (input == null ? "null" : input.getClass().getSimpleName()));
    }

    private static String joinTextContents(List<? extends Content> contents, String context) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < contents.size(); i++) {
            Content content = contents.get(i);
            if (!(content instanceof TextContent textContent)) {
                throw new UnsupportedFeatureException(
                        "Inference4jDecisionModel supports only TextContent in " + context
                                + ", got " + (content == null ? "null" : content.type()));
            }
            if (i > 0) {
                sb.append('\n');
            }
            sb.append(textContent.text());
        }
        return sb.toString();
    }

    private static String messagesToJson(List<ChatMessage> messages) {
        List<Map<String, Object>> entries = new ArrayList<>(messages.size());
        for (ChatMessage message : messages) {
            if (message instanceof SystemMessage systemMessage) {
                Map<String, Object> entry = new LinkedHashMap<>();
                entry.put("role", "system");
                entry.put("text", systemMessage.text());
                entries.add(entry);
            } else if (message instanceof UserMessage userMessage) {
                Map<String, Object> entry = new LinkedHashMap<>();
                entry.put("role", "user");
                if (userMessage.name() != null) {
                    entry.put("name", userMessage.name());
                }
                entry.put("text", joinTextContents(userMessage.contents(), "UserMessage"));
                entries.add(entry);
            } else if (message instanceof AiMessage aiMessage) {
                boolean hasText = aiMessage.text() != null && !aiMessage.text().isEmpty();
                boolean hasToolCalls = aiMessage.hasToolExecutionRequests();
                if (!hasText && !hasToolCalls) {
                    continue;
                }
                Map<String, Object> entry = new LinkedHashMap<>();
                entry.put("role", "assistant");
                if (hasText) {
                    entry.put("text", aiMessage.text());
                }
                if (hasToolCalls) {
                    List<Map<String, Object>> calls = new ArrayList<>(aiMessage.toolExecutionRequests().size());
                    for (ToolExecutionRequest request : aiMessage.toolExecutionRequests()) {
                        Map<String, Object> call = new LinkedHashMap<>();
                        putIfNotNull(call, "id", request.id());
                        call.put("name", request.name());
                        putIfNotNull(call, "arguments", request.arguments());
                        calls.add(call);
                    }
                    entry.put("tool_calls", calls);
                }
                entries.add(entry);
            } else if (message instanceof ToolExecutionResultMessage result) {
                Map<String, Object> entry = new LinkedHashMap<>();
                entry.put("role", "tool");
                putIfNotNull(entry, "tool_call_id", result.id());
                entry.put("name", result.toolName());
                entry.put("text", joinTextContents(result.contents(), "ToolExecutionResultMessage"));
                if (Boolean.TRUE.equals(result.isError())) {
                    entry.put("is_error", true);
                }
                entries.add(entry);
            } else {
                throw new UnsupportedFeatureException(
                        "Inference4jDecisionModel does not support "
                                + (message == null ? "null" : message.getClass().getSimpleName())
                                + " in MessagesInput. Supported: SystemMessage, UserMessage, AiMessage, "
                                + "ToolExecutionResultMessage");
            }
        }
        if (entries.isEmpty()) {
            throw new IllegalArgumentException(
                    "MessagesInput has nothing to send: AiMessages without text or tool calls are skipped");
        }
        StringBuilder sb = new StringBuilder();
        writeJsonValue(sb, entries);
        return sb.toString();
    }

    private static void putIfNotNull(Map<String, Object> map, String key, Object value) {
        if (value != null) {
            map.put(key, value);
        }
    }

    private static void writeJsonValue(StringBuilder sb, Object value) {
        if (value == null) {
            sb.append("null");
        } else if (value instanceof String str) {
            writeJsonString(sb, str);
        } else if (value instanceof Boolean) {
            sb.append(value);
        } else if (value instanceof Number number) {
            if ((number instanceof Double d && !Double.isFinite(d))
                    || (number instanceof Float f && !Float.isFinite(f))) {
                throw new IllegalArgumentException(
                        "Non-finite number is not valid JSON in FieldsInput: " + number);
            }
            sb.append(number);
        } else if (value instanceof TextContent textContent) {
            writeJsonString(sb, textContent.text());
        } else if (value instanceof Content content) {
            throw new UnsupportedFeatureException(
                    "Inference4jDecisionModel supports only TextContent in FieldsInput, got " + content.type());
        } else if (value instanceof Map<?, ?> map) {
            sb.append('{');
            Iterator<? extends Map.Entry<?, ?>> it = map.entrySet().iterator();
            while (it.hasNext()) {
                Map.Entry<?, ?> entry = it.next();
                writeJsonString(sb, String.valueOf(entry.getKey()));
                sb.append(':');
                writeJsonValue(sb, entry.getValue());
                if (it.hasNext()) {
                    sb.append(',');
                }
            }
            sb.append('}');
        } else if (value instanceof Collection<?> collection) {
            if (!collection.isEmpty() && allTextContents(collection)) {
                List<TextContent> textContents = new ArrayList<>(collection.size());
                for (Object item : collection) {
                    textContents.add((TextContent) item);
                }
                writeJsonString(sb, joinTextContents(textContents, "FieldsInput"));
                return;
            }
            sb.append('[');
            Iterator<?> it = collection.iterator();
            while (it.hasNext()) {
                writeJsonValue(sb, it.next());
                if (it.hasNext()) {
                    sb.append(',');
                }
            }
            sb.append(']');
        } else {
            throw new IllegalArgumentException(
                    "Unsupported value type in FieldsInput: " + value.getClass().getName());
        }
    }

    private static boolean allTextContents(Collection<?> collection) {
        for (Object item : collection) {
            if (!(item instanceof TextContent)) {
                return false;
            }
        }
        return true;
    }

    private static void writeJsonString(StringBuilder sb, String value) {
        sb.append('"');
        for (int i = 0; i < value.length(); i++) {
            char c = value.charAt(i);
            switch (c) {
                case '"' -> sb.append("\\\"");
                case '\\' -> sb.append("\\\\");
                case '\b' -> sb.append("\\b");
                case '\f' -> sb.append("\\f");
                case '\n' -> sb.append("\\n");
                case '\r' -> sb.append("\\r");
                case '\t' -> sb.append("\\t");
                default -> {
                    if (c < 0x20) {
                        sb.append(String.format("\\u%04x", (int) c));
                    } else {
                        sb.append(c);
                    }
                }
            }
        }
        sb.append('"');
    }
}
