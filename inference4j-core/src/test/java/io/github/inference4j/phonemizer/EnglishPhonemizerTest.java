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
package io.github.inference4j.phonemizer;

import io.github.inference4j.exception.InferenceException;
import io.github.inference4j.exception.ModelSourceException;
import io.github.inference4j.model.LocalModelSource;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.net.URISyntaxException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

/**
 * {@link EnglishPhonemizer} on a tiny lexicon (entries copied from misaki's {@code us_gold.json},
 * {@code us_silver.json} and Kitten's CMUdict), with the neural fallback off. Expected strings are misaki 0.9.4's
 * output on the same tiny lexicon with spaCy tags.
 */
class EnglishPhonemizerTest {

    private static Path models;
    private static EnglishPhonemizer phonemizer;

    @BeforeAll
    static void load() throws URISyntaxException {
        models = Path.of(EnglishPhonemizerTest.class.getResource("/phonemizer/g2p-tiny").toURI()).getParent();
        phonemizer = tiny().build();
    }

    @AfterAll
    static void close() {
        phonemizer.close();
    }

    private static EnglishPhonemizer.Builder tiny() {
        return EnglishPhonemizer.builder()
                .modelSource(new LocalModelSource(models))
                .modelId("g2p-tiny")
                .neuralFallback(false)
                .normalizeText(false);
    }

    @Test
    void articlesFollowTheNextSound() {
        assertThat(phonemizer.phonemize("The apple and the pear.")).isEqualTo("ði ˈæpᵊl ænd ðə pˈɛɹ.");
        assertThat(phonemizer.phonemize("I want an orange and a plum.")).isEqualTo("ˌI wˈɑnt ɐn ˈɔɹᵊnʤ ænd ɐ plˈʌm.");
    }

    @Test
    void toFollowsTheNextSound() {
        assertThat(phonemizer.phonemize("I want to eat and to go.")).isEqualTo("ˌI wˈɑnt tʊ ˈit ænd tə ɡˌO.");
    }

    @Test
    void inIsStressedOnlyAsAParticle() {
        assertThat(phonemizer.phonemize("Put it in the box.")).isEqualTo("pˌʊt ɪt ɪn ðə bˈɑks.");
        assertThat(phonemizer.phonemize("Come in.")).isEqualTo("kˈʌm ˈɪn.");
    }

    @Test
    void usedToIsReadAsTheHabitualPast() {
        assertThat(phonemizer.phonemize("He used to swim, and he used a boat."))
                .isEqualTo("hˌi jˈust tə swˈɪm, ænd hi jˈuzd ɐ bˈOt.");
    }

    @Test
    void inflectedFormsMissingFromTheLexiconUseTheSuffixRules() {
        assertThat(phonemizer.phonemize("The cats jumped while the dogs were hopping and making noise."))
                .isEqualTo("ðə kˈæts ʤˈʌmpt wˌIl ðə dˈɔɡz wɜɹ hˈɑpɪŋ ænd mˌAkɪŋ nˈYz.");
        assertThat(phonemizer.phonemize("They wished and waited at the parties."))
                .isEqualTo("ðˌA wˈɪʃt ænd wˈATᵻd æt ðə pˈɑɹTiz.");
        assertThat(phonemizer.phonemize("He passes the box.")).isEqualTo("hˌi pˈæsᵻz ðə bˈɑks.");
    }

    @Test
    void acronymsMissingFromTheLexiconAreSpelled() {
        assertThat(phonemizer.phonemize("The FBI and NASA.")).isEqualTo("ði ˌɛfbˌiˈI ænd nˈæsə.");
    }

    @Test
    void capitalizedWordsGetStress() {
        assertThat(phonemizer.phonemize("Hello world.")).isEqualTo("həlˈO wˈɜɹld.");
        assertThat(phonemizer.phonemize("HELLO world.")).isEqualTo("həlˈO wˈɜɹld.");
        assertThat(phonemizer.phonemize("There is one cat.")).isEqualTo("ðˌɛɹ ɪz wˈʌn kˈæt.");
    }

    @Test
    void digitsLeftByTheTextAreReadByTheLexicon() {
        assertThat(phonemizer.phonemize("In 1984 there were 3 cats."))
                .isEqualTo("ɪn nˌIntˈin ˈATi fˈɔɹ ðɛɹ wɜɹ θɹˈi kˈæts.");
    }

    @Test
    void hyphenatedCompoundsAreReadAsOneWord() {
        assertThat(phonemizer.phonemize("A well-known state-of-the-art twenty-first-century x-ray."))
                .isEqualTo("ɐ wˌɛlnˈOn stˈAtʌvðiˈɑɹt twˈɛntifˌɜɹstsˈɛnʧəɹi ˈɛksɹˌA.");
    }

    @Test
    void contractionsAreReadFromTheLexicon() {
        assertThat(phonemizer.phonemize("I can't swim, it's cold.")).isEqualTo("ˌI kˈænt swˈɪm, ɪts kˈOld.");
    }

    @Test
    void silverEntriesAreUsedWhenGoldHasNone() {
        assertThat(phonemizer.phonemize("The startup is cold.")).isEqualTo("ðə stˈɑɹTʌp ɪz kˈOld.");
    }

    @Test
    void homographReadingFollowsTheTag() {
        try (EnglishPhonemizer tagged = tiny().posTagger(fixed("PRP", "VBP", "DT", "JJ", "NN", "DT", "NN", "."))
                .build()) {
            assertThat(tagged.phonemize("They record a new record every year."))
                    .isEqualTo("ðˌA ɹəkˈɔɹd ɐ nˈu ɹˈɛkəɹd ˈɛvəɹi jˈɪɹ.");
        }
        try (EnglishPhonemizer tagged = tiny().posTagger(fixed("PRP", "VBD", "PRP", ".")).build()) {
            assertThat(tagged.phonemize("I read it.")).isEqualTo("ˌI ɹˈɛd ɪt.");
        }
    }

    @Test
    void homographsListsTheLexiconsPartOfSpeechWords() {
        assertThat(phonemizer.homographs()).contains("record", "read", "close", "live").doesNotContain("cold");
        assertThatThrownBy(() -> phonemizer.homographs().add("cold"))
                .isInstanceOf(UnsupportedOperationException.class);
    }

    @Test
    void heuristicTaggerReadsHomographsFromContext() {
        HeuristicPosTagger rules = new HeuristicPosTagger(phonemizer.homographs());
        assertThat(rules.tag(List.of("They", "record", "a", "new", "record", ".")))
                .containsExactly(null, "VB", null, null, "NN", null);
        try (EnglishPhonemizer explicit = tiny().posTagger(rules).build()) {
            assertThat(explicit.phonemize("They record a new record every year."))
                    .isEqualTo(phonemizer.phonemize("They record a new record every year."))
                    .isEqualTo("ðˌA ɹəkˈɔɹd ɐ nˈu ɹˈɛkəɹd ˈɛvəɹi jˈɪɹ.");
        }
    }

    @Test
    void homographsWithoutTagsTakeTheDefaultReading() {
        try (EnglishPhonemizer untagged = tiny().posTagger(PosTagger.none()).build()) {
            assertThat(untagged.phonemize("They record a new record every year."))
                    .isEqualTo("ðˌA ɹˈɛkəɹd ɐ nˈu ɹˈɛkəɹd ˈɛvəɹi jˈɪɹ.");
            assertThat(untagged.phonemize("I read it.")).isEqualTo("ˌI ɹˈid ɪt.");
        }
    }

    @Test
    void defaultTaggerReadsHomographsFromContext() {
        assertThat(phonemizer.phonemize("They record a new record every year."))
                .isEqualTo("ðˌA ɹəkˈɔɹd ɐ nˈu ɹˈɛkəɹd ˈɛvəɹi jˈɪɹ.");
        assertThat(phonemizer.phonemize("I read it yesterday.")).startsWith("ˌI ɹˈɛd");
        assertThat(phonemizer.phonemize("They live near the store.")).startsWith("ðˌA lˈɪv");
        assertThat(phonemizer.phonemize("Please close the door.")).contains("klˈOz");
    }

    @Test
    void userEntriesTakePrecedenceOverTheLexicon() {
        try (EnglishPhonemizer custom = tiny()
                .lexicon(Map.of("inference4j", "ˌɪnfəɹəns fˈɔɹ ʤˈA", "cat", "kˈIt"))
                .build()) {
            assertThat(custom.phonemize("I want inference4j.")).isEqualTo("ˌI wˈɑnt ˌɪnfəɹəns fˈɔɹ ʤˈA.");
            assertThat(custom.phonemize("The cat and the cats.")).isEqualTo("ðə kˈIt ænd ðə kˈIts.");
        }
    }

    @Test
    void wordsMissingFromTheLexiconComeFromCmuDict() {
        PhonemizedText text = phonemizer.phonemizeDetailed("Kevin met Diego.");

        assertThat(text.phonemes()).isEqualTo("kˈɛvən mˈɛt diˈAɡO.");
        assertThat(text.tokens()).extracting(PhonemizedToken::source).containsExactly(
                PhonemeSource.CMUDICT, PhonemeSource.LEXICON, PhonemeSource.CMUDICT, PhonemeSource.PUNCTUATION);
    }

    @Test
    void wordsNothingCanSayAreLeftOutAndReported() {
        PhonemizedText text = phonemizer.phonemizeDetailed("Kevin met Zork.");

        assertThat(text.phonemes()).isEqualTo("kˈɛvən mˈɛt .");
        assertThat(text.unspoken()).containsExactly("Zork");
    }

    @Test
    void textIsExpandedToItsSpokenForm() {
        try (EnglishPhonemizer normalizing = tiny().normalizeText(true).build()) {
            assertThat(normalizing.phonemizeDetailed("The meeting is at 3:45pm on 2026-10-13.").text())
                    .isEqualTo("The meeting is at three forty-five PM on October thirteenth, twenty twenty-six.");
            assertThat(normalizing.phonemizeDetailed("Lunch was $12.50 for 1,234 people.").text())
                    .isEqualTo("Lunch was twelve dollars and fifty cents for one thousand, two hundred and "
                            + "thirty-four people.");
            assertThat(normalizing.phonemizeDetailed("Dr. Smith ran 5km in 1999, see fig. 3.").text())
                    .isEqualTo("Doctor Smith ran five kilometres in nineteen ninety-nine, see figure three.");
            assertThat(normalizing.phonemizeDetailed("Call 555-0123 or wait 1/2 an hour.").text())
                    .isEqualTo("Call five five five, zero one two, three or wait a half an hour.");
        }
    }

    @Test
    void normalizeGivesTheTextThePhonemizerReads() {
        try (EnglishPhonemizer normalizing = tiny().normalizeText(true).build()) {
            String text = "Dr. Smith paid $12.50 on 2026-10-13.";
            String normalized = normalizing.normalize(text);

            assertThat(normalized).isEqualTo(normalizing.phonemizeDetailed(text).text());
            assertThat(normalizing.normalize(normalized)).isEqualTo(normalized);
        }
        assertThat(phonemizer.normalize("  Dr. Smith  ")).isEqualTo("Dr. Smith");
    }

    @Test
    void emptyTextGivesNoPhonemes() {
        assertThat(phonemizer.phonemize("   ")).isEmpty();
    }

    @Test
    void taggerMustTagEveryToken() {
        try (EnglishPhonemizer broken = tiny().posTagger(tokens -> List.of("NN")).build()) {
            assertThatThrownBy(() -> broken.phonemize("The cat and the dog."))
                    .isInstanceOf(InferenceException.class)
                    .hasMessageContaining("PosTagger");
        }
    }

    @Test
    void sharedPhonemizerGivesTheSameAnswerOnEveryThread() throws Exception {
        String sentence = "The cats jumped while the dogs were hopping and making noise.";
        String expected = phonemizer.phonemize(sentence);
        ExecutorService pool = Executors.newFixedThreadPool(4);
        try {
            List<Future<String>> results = new ArrayList<>();
            for (int i = 0; i < 32; i++) {
                results.add(pool.submit(() -> phonemizer.phonemize(sentence)));
            }
            for (Future<String> result : results) {
                assertThat(result.get()).isEqualTo(expected);
            }
        } finally {
            pool.shutdownNow();
        }
    }

    @Test
    void buildNamesTheMissingLexicon(@TempDir Path dir) throws IOException {
        Path model = Files.createDirectory(dir.resolve("partial"));
        Files.writeString(model.resolve("config.json"), "{}");

        assertThatThrownBy(() -> EnglishPhonemizer.builder()
                .modelSource(new LocalModelSource(dir))
                .modelId("partial")
                .neuralFallback(false)
                .build())
                .isInstanceOf(ModelSourceException.class)
                .hasMessageContaining("us_gold.json");
    }

    @Test
    void neuralFallbackNeedsTheOnnxFiles() {
        assertThatThrownBy(() -> EnglishPhonemizer.builder()
                .modelSource(new LocalModelSource(models))
                .modelId("g2p-tiny")
                .build())
                .isInstanceOf(ModelSourceException.class)
                .hasMessageContaining("encoder_model.onnx");
    }

    /** A tagger that returns the same tags for every sentence. */
    private static PosTagger fixed(String... tags) {
        return tokens -> {
            assertThat(tokens).hasSize(tags.length);
            return List.of(tags);
        };
    }
}
