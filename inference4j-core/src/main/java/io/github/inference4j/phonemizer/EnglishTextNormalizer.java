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

import java.text.Normalizer;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Function;
import java.util.regex.MatchResult;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Expands English text to its spoken form before phonemization: dates, times, phone numbers, money, fractions,
 * versions, magnitudes ({@code $24.5B}), units, abbreviations, Roman numerals after a context word, ordinals,
 * ranges, symbols and numbers. Sentence punctuation is kept, since speech models use it for prosody.
 *
 * <p>Ported from the text normalizer of KittenTTS ({@code kittenml/kittentts2_tiny/frontend/tts_norm.py},
 * https://github.com/KittenML/KittenTTS, Apache-2.0), the front end Kitten TTS 2 was trained with. Its tables are
 * kept as they are, including British spellings such as "kilometres", so the output matches what the models saw.
 * Rules run in a fixed order: dates and times before the generic number rule.
 */
final class EnglishTextNormalizer {

    private static final int FLAGS = Pattern.UNICODE_CHARACTER_CLASS;
    private static final int FLAGS_I = Pattern.UNICODE_CHARACTER_CLASS | Pattern.CASE_INSENSITIVE;

    private static final String[] MONTHS = {
            "January", "February", "March", "April", "May", "June", "July",
            "August", "September", "October", "November", "December"
    };

    private static final Map<String, String> UNITS = orderedMap(
            "km", "kilometres", "mi", "miles", "cm", "centimetres", "mm", "millimetres",
            "kg", "kilograms", "lb", "pounds", "lbs", "pounds", "oz", "ounces",
            "ml", "millilitres", "l", "litres", "ft", "feet", "in", "inches",
            "hr", "hours", "hrs", "hours", "min", "minutes", "mins", "minutes",
            "sec", "seconds", "secs", "seconds", "ms", "milliseconds",
            "gb", "gigabytes", "mb", "megabytes", "kb", "kilobytes", "tb", "terabytes",
            "hz", "hertz", "khz", "kilohertz", "mhz", "megahertz", "ghz", "gigahertz",
            "kw", "kilowatts", "mph", "miles per hour", "kph", "kilometres per hour");

    private static final Map<String, String> MAGNITUDES = Map.of(
            "k", "thousand", "m", "million", "b", "billion", "t", "trillion");

    private static final Map<String, String> FRACTIONS = Map.of(
            "1/2", "a half", "1/3", "a third", "2/3", "two thirds",
            "1/4", "a quarter", "3/4", "three quarters", "1/8", "an eighth");

    private static final Map<String, String> ABBREVIATIONS = orderedMap(
            "mr", "Mister", "mrs", "Missus", "ms", "Miss", "dr", "Doctor",
            "prof", "Professor", "rev", "Reverend", "hon", "Honourable",
            "ext", "extension", "approx", "approximately", "vs", "versus",
            "est", "estimated", "dept", "department", "univ", "university",
            "fig", "figure", "eq", "equation", "ref", "reference", "vol", "volume",
            "incl", "including", "excl", "excluding", "min", "minimum",
            "max", "maximum", "avg", "average", "mt", "mount", "ft", "fort",
            "appt", "appointment", "pp", "pages", "jr", "Junior", "sr", "Senior",
            "inc", "Incorporated", "ltd", "Limited", "corp", "Corporation",
            "mins", "minutes", "hrs", "hours", "wks", "weeks", "yrs", "years");

    // Days, then month abbreviations: matched case-sensitively, unlike the abbreviations above
    private static final Map<String, String> DAYS_AND_MONTHS = orderedMap(
            "Mon", "Monday", "Tue", "Tuesday", "Tues", "Tuesday",
            "Wed", "Wednesday", "Weds", "Wednesday", "Thu", "Thursday",
            "Thur", "Thursday", "Thurs", "Thursday", "Fri", "Friday",
            "Sat", "Saturday", "Sun", "Sunday",
            "Jan", "January", "Feb", "February", "Mar", "March",
            "Apr", "April", "Jun", "June", "Jul", "July", "Aug", "August",
            "Sep", "September", "Sept", "September", "Oct", "October",
            "Nov", "November", "Dec", "December");

    private static final Map<String, String> SYMBOLS = orderedMap(
            "%", " percent ", "&", " and ", "@", " at ", "+", " plus ",
            "=", " equals ", "×", " times ", "÷", " divided by ",
            "<", " less than ", ">", " greater than ", "~", " about ",
            "°", " degrees ", "€", " euros ", "£", " pounds ", "¥", " yen ",
            "©", " copyright ", "™", " trademark ", "§", " section ");

    private static final Map<String, Integer> ROMAN = orderedIntMap(
            "i", 1, "ii", 2, "iii", 3, "iv", 4, "v", 5, "vi", 6, "vii", 7,
            "viii", 8, "ix", 9, "x", 10, "xi", 11, "xii", 12);

    private static final String ROMAN_CONTEXT = "(?:chapter|section|part|volume|book|act|phase|appendix|world war"
            + "|type|class|figure|table|step|stage)";

    private static final Pattern URL = Pattern.compile("https?://\\S+|www\\.\\S+", FLAGS);
    private static final Pattern EMAIL = Pattern.compile("\\b[\\w.+-]+@[\\w-]+\\.[\\w.]+\\b", FLAGS);
    private static final Pattern EG = Pattern.compile("\\be\\.\\s?g\\.", FLAGS_I);
    private static final Pattern IE = Pattern.compile("\\bi\\.\\s?e\\.", FLAGS_I);
    private static final Pattern ETC = Pattern.compile("\\betc\\.", FLAGS_I);
    private static final Pattern VS = Pattern.compile("\\bvs\\.?\\b", FLAGS_I);
    private static final Pattern ISO_DATE = Pattern.compile("\\b(\\d{4})-(\\d{1,2})-(\\d{1,2})\\b", FLAGS);
    private static final Pattern SLASH_DATE = Pattern.compile("\\b(\\d{1,2})/(\\d{1,2})/(\\d{2,4})\\b", FLAGS);
    private static final Pattern MONTH_DATE = Pattern.compile(
            "\\b(" + String.join("|", MONTHS) + ")\\s+(\\d{1,2}),?\\s+(\\d{4})\\b", FLAGS_I);
    private static final Pattern TIME = Pattern.compile("\\b(\\d{1,2}):(\\d{2})(?:\\s*([ap]\\.?m\\.?))?", FLAGS_I);
    private static final Pattern BARE_HOUR = Pattern.compile("\\b(\\d{1,2})\\s*([ap])\\.?m\\.?(?![a-z])", FLAGS_I);
    private static final Pattern PHONE = Pattern.compile(
            "\\b(?:\\+?1[-.\\s]?)?(?:\\(\\d{3}\\)|\\d{3})[-.\\s]\\d{3}[-.\\s]?\\d{0,4}\\b", FLAGS);
    private static final Pattern MONEY = Pattern.compile(
            "\\$\\s?(\\d[\\d,]*(?:\\.\\d+)?)(?:\\s?([KkMmBbTt])\\b)?", FLAGS);
    private static final Pattern MAGNITUDE = Pattern.compile("\\b(\\d[\\d,]*(?:\\.\\d+)?)\\s*([KMBT])\\b", FLAGS);
    private static final Pattern FRACTION = Pattern.compile("\\b(\\d{1,3})/(\\d{1,3})\\b", FLAGS);
    private static final Pattern VERSION = Pattern.compile("\\b(\\d+)\\.(\\d+)\\.(\\d+)\\b", FLAGS);
    private static final Pattern UNIT = Pattern.compile("\\b(\\d[\\d,]*(?:\\.\\d+)?)\\s?("
            + String.join("|", UNITS.keySet().stream().sorted(Comparator.comparingInt(String::length).reversed())
            .toList()) + ")\\b", FLAGS_I);
    private static final Pattern DEGREES = Pattern.compile("([-−]?[\\d.]+)\\s?°\\s?([CF])\\b", FLAGS);
    private static final Pattern SAINT = Pattern.compile("\\bSt\\.\\s+(?=[A-Z])", FLAGS);
    private static final Pattern STREET_AT_END = Pattern.compile("\\bSt\\.(?=\\s*$)", FLAGS);
    private static final Pattern STREET_BEFORE_QUOTE = Pattern.compile("\\bSt\\.(?=\\s*[\"')])", FLAGS);
    private static final Pattern STREET = Pattern.compile("\\bSt\\.(?!\\s+[A-Z])", FLAGS);
    private static final Pattern AVENUE = Pattern.compile("\\bAve\\.", FLAGS);
    private static final Pattern ROAD = Pattern.compile("\\bRd\\.", FLAGS);
    private static final Pattern BOULEVARD = Pattern.compile("\\bBlvd\\.", FLAGS);
    private static final Pattern NUMBER_ABBREVIATION = Pattern.compile("\\bNo\\.\\s*(?=\\d)", FLAGS);
    private static final Pattern NUMBERS_ABBREVIATION = Pattern.compile("\\bNos\\.\\s*(?=\\d)", FLAGS);
    private static final Map<Pattern, String> DAY_MONTH_PATTERNS = patterns(DAYS_AND_MONTHS, FLAGS);
    private static final Map<Pattern, String> ABBREVIATION_PATTERNS = patterns(ABBREVIATIONS, FLAGS_I);
    private static final Pattern ROMAN_NUMERAL = Pattern.compile(
            "\\b(" + ROMAN_CONTEXT + ")\\s+([IVX]{1,4})\\b", FLAGS_I);
    private static final Pattern ORDINAL = Pattern.compile("\\b(\\d+)(?:st|nd|rd|th)\\b", FLAGS_I);
    private static final Pattern RANGE = Pattern.compile("\\b(\\d+)\\s?[-–—]\\s?(\\d+)\\b", FLAGS);
    private static final Pattern MINUS = Pattern.compile("(?<![\\w.])[-−](\\d)", FLAGS);
    private static final Pattern NUMBER = Pattern.compile("\\b\\d[\\d,]*(?:\\.\\d+)?\\b", FLAGS);
    private static final Pattern FOUR_DIGITS = Pattern.compile("\\d{4}", FLAGS);
    private static final Pattern STRAY = Pattern.compile("[_*`^|\\\\/\\[\\]{}<>]", FLAGS);
    private static final Pattern SPACE_BEFORE_PUNCTUATION = Pattern.compile("\\s+([.,!?;])", FLAGS);
    private static final Pattern PUNCTUATION_WITHOUT_SPACE = Pattern.compile(
            "([.,!?;])(?=[^\\s\"',.!?;])", FLAGS);
    private static final Pattern SPACES = Pattern.compile("\\s{2,}", FLAGS);
    private static final Pattern NON_DIGIT = Pattern.compile("\\D", FLAGS);

    private EnglishTextNormalizer() {
    }

    /** Expands {@code text} to spoken form; keeps {@code . , ! ? ;} and dashes. */
    static String normalize(String text) {
        String s = Normalizer.normalize(text, Normalizer.Form.NFKC);
        s = s.replace("’", "'").replace("‘", "'")
                .replace("“", "\"").replace("”", "\"")
                .replace("—", " - ").replace("–", "-").replace("…", "...");
        s = URL.matcher(s).replaceAll(" link ");
        s = EMAIL.matcher(s).replaceAll(" email address ");
        s = EG.matcher(s).replaceAll("for example,");
        s = IE.matcher(s).replaceAll("that is,");
        s = ETC.matcher(s).replaceAll("etcetera");
        s = VS.matcher(s).replaceAll("versus");
        s = dates(s);
        s = times(s);
        s = bareHours(s);
        s = phones(s);
        s = money(s);
        s = versions(s);
        s = fractions(s);
        s = magnitudes(s);
        s = units(s);
        s = abbreviations(s);
        s = romans(s);
        s = replace(ORDINAL, s, m -> NumberWords.ordinal(Long.parseLong(m.group(1))));
        s = replace(RANGE, s, m -> card(m.group(1)) + " to " + card(m.group(2)));
        for (Map.Entry<String, String> symbol : SYMBOLS.entrySet()) {
            s = s.replace(symbol.getKey(), symbol.getValue());
        }
        s = numbers(s);
        // a colon that survived the time rule becomes a comma: same pause, no stray token
        s = s.replace(":", ",");
        s = STRAY.matcher(s).replaceAll(" ");
        s = SPACE_BEFORE_PUNCTUATION.matcher(s).replaceAll("$1");
        s = PUNCTUATION_WITHOUT_SPACE.matcher(s).replaceAll("$1 ");
        s = SPACES.matcher(s).replaceAll(" ");
        return s.strip();
    }

    private static String dates(String s) {
        s = replace(ISO_DATE, s, m -> {
            int month = Integer.parseInt(m.group(2));
            int day = Integer.parseInt(m.group(3));
            if (month < 1 || month > 12 || day < 1 || day > 31) {
                return m.group();
            }
            return MONTHS[month - 1] + " " + NumberWords.ordinal(day) + ", " + year(Long.parseLong(m.group(1)));
        });
        s = replace(SLASH_DATE, s, m -> {
            int month = Integer.parseInt(m.group(1));
            int day = Integer.parseInt(m.group(2));
            long year = Long.parseLong(m.group(3));
            if (month < 1 || month > 12 || day < 1 || day > 31) {
                return m.group();
            }
            if (year < 100) {
                year += year < 50 ? 2000 : 1900;
            }
            return MONTHS[month - 1] + " " + NumberWords.ordinal(day) + ", " + year(year);
        });
        return replace(MONTH_DATE, s, m -> m.group(1) + " " + NumberWords.ordinal(Long.parseLong(m.group(2)))
                + ", " + year(Long.parseLong(m.group(3))));
    }

    /**
     * The am/pm group ends in an optional "." and can swallow a sentence-final period; put it back when the match
     * ended the sentence.
     */
    private static String keepFinalDot(String input, MatchResult m, String out) {
        if (!m.group().endsWith(".")) {
            return out;
        }
        String rest = input.substring(m.end());
        String stripped = rest.strip();
        if (stripped.isEmpty()
                || (Character.isWhitespace(rest.charAt(0)) && Character.isUpperCase(stripped.charAt(0)))) {
            return out + ".";
        }
        return out;
    }

    private static String times(String s) {
        return replace(TIME, s, m -> {
            int hour = Integer.parseInt(m.group(1));
            int minute = Integer.parseInt(m.group(2));
            String ampm = m.group(3) == null ? "" : m.group(3).toLowerCase();
            if (hour > 23 || minute > 59) {
                return m.group();
            }
            String suffix = "";
            if (!ampm.isEmpty()) {
                suffix = ampm.startsWith("a") ? " AM" : " PM";
            } else if (hour == 0) {
                hour = 12;
                suffix = " AM";
            }
            int spokenHour = hour <= 12 || suffix.isEmpty() ? hour : hour - 12;
            String spoken;
            if (minute == 0) {
                spoken = suffix.isEmpty() ? card(hour) + " o'clock" : card(hour <= 12 ? hour : hour - 12);
            } else if (minute < 10) {
                spoken = card(spokenHour) + " oh " + card(minute);
            } else {
                spoken = card(spokenHour) + " " + card(minute);
            }
            return keepFinalDot(s, m, spoken + suffix);
        });
    }

    private static String bareHours(String s) {
        return replace(BARE_HOUR, s, m -> {
            int hour = Integer.parseInt(m.group(1));
            if (hour < 1 || hour > 12) {
                return m.group();
            }
            String meridiem = m.group(2).toLowerCase().startsWith("a") ? "AM" : "PM";
            return keepFinalDot(s, m, card(hour) + " " + meridiem);
        });
    }

    private static String phones(String s) {
        return replace(PHONE, s, m -> {
            String digits = NON_DIGIT.matcher(m.group()).replaceAll("");
            if (digits.length() < 7 || digits.length() > 11) {
                return m.group();
            }
            List<String> groups = new ArrayList<>();
            int i = 0;
            if (digits.length() == 11 && digits.charAt(0) == '1') {
                groups.add("one");
                i = 1;
            }
            int[][] spans = {{i, i + 3}, {i + 3, i + 6}, {i + 6, digits.length()}};
            for (int[] span : spans) {
                if (span[0] < digits.length()) {
                    String part = digits.substring(span[0], Math.min(span[1], digits.length()));
                    groups.add(spellDigits(part));
                }
            }
            return String.join(", ", groups.stream().filter(g -> !g.isEmpty()).toList());
        });
    }

    private static String money(String s) {
        return replace(MONEY, s, m -> {
            String amount = m.group(1).replace(",", "");
            String magnitude = m.group(2) == null ? "" : m.group(2).toLowerCase();
            if (!magnitude.isEmpty()) {
                String whole;
                int dot = amount.indexOf('.');
                if (dot < 0 || Double.parseDouble(amount) == Math.floor(Double.parseDouble(amount))) {
                    whole = card((long) Double.parseDouble(amount));
                } else {
                    whole = card((long) Double.parseDouble(amount)) + " point "
                            + spellDigits(amount.substring(dot + 1));
                }
                return whole + " " + MAGNITUDES.get(magnitude) + " dollars";
            }
            int dot = amount.indexOf('.');
            if (dot >= 0) {
                long dollars = parseLong(amount.substring(0, dot));
                String cents = (amount.substring(dot + 1) + "00").substring(0, 2);
                String spoken = card(dollars) + " dollar" + (dollars == 1 ? "" : "s");
                long centValue = Long.parseLong(cents);
                if (centValue != 0) {
                    return spoken + " and " + card(centValue) + " cent" + (centValue == 1 ? "" : "s");
                }
                return spoken;
            }
            long dollars = parseLong(amount);
            return card(dollars) + " dollar" + (dollars == 1 ? "" : "s");
        });
    }

    private static String magnitudes(String s) {
        return replace(MAGNITUDE, s, m -> decimal(m.group(1)) + " " + MAGNITUDES.get(m.group(2).toLowerCase()));
    }

    private static String fractions(String s) {
        return replace(FRACTION, s, m -> {
            String key = Integer.parseInt(m.group(1)) + "/" + Integer.parseInt(m.group(2));
            String known = FRACTIONS.get(key);
            if (known != null) {
                return known;
            }
            long numerator = Long.parseLong(m.group(1));
            long denominator = Long.parseLong(m.group(2));
            if (denominator == 0) {
                return m.group();
            }
            return card(numerator) + " " + NumberWords.ordinal(denominator) + (numerator != 1 ? "s" : "");
        });
    }

    private static String versions(String s) {
        return replace(VERSION, s, m -> card(m.group(1)) + " point " + card(m.group(2)) + " point "
                + card(m.group(3)));
    }

    private static String units(String s) {
        s = replace(UNIT, s, m -> {
            String number = m.group(1);
            String word = UNITS.get(m.group(2).toLowerCase());
            String plain = number.replace(",", "");
            if ((plain.equals("1") || plain.equals("1.0")) && word.endsWith("s")) {
                word = stripTrailing(word, 's');
            }
            return decimal(number) + " " + word;
        });
        return replace(DEGREES, s, m -> {
            String raw = m.group(1);
            boolean negative = raw.charAt(0) == '-' || raw.charAt(0) == '−';
            String value = decimal(negative ? raw.substring(1) : raw);
            String scale = m.group(2).equals("C") ? "Celsius" : "Fahrenheit";
            return (negative ? "minus " : "") + value + " degrees " + scale;
        });
    }

    private static String abbreviations(String s) {
        // St. is ambiguous: "St. Paul" is Saint, "Paul St." is Street
        s = SAINT.matcher(s).replaceAll("Saint ");
        s = STREET_AT_END.matcher(s).replaceAll("Street.");
        s = STREET_BEFORE_QUOTE.matcher(s).replaceAll("Street.");
        s = STREET.matcher(s).replaceAll("Street");
        s = AVENUE.matcher(s).replaceAll("Avenue");
        s = ROAD.matcher(s).replaceAll("Road");
        s = BOULEVARD.matcher(s).replaceAll("Boulevard");
        s = NUMBER_ABBREVIATION.matcher(s).replaceAll("number ");
        s = NUMBERS_ABBREVIATION.matcher(s).replaceAll("numbers ");
        for (Map.Entry<Pattern, String> entry : DAY_MONTH_PATTERNS.entrySet()) {
            s = entry.getKey().matcher(s).replaceAll(Matcher.quoteReplacement(entry.getValue()));
        }
        for (Map.Entry<Pattern, String> entry : ABBREVIATION_PATTERNS.entrySet()) {
            s = entry.getKey().matcher(s).replaceAll(Matcher.quoteReplacement(entry.getValue()));
        }
        return s;
    }

    private static String romans(String s) {
        return replace(ROMAN_NUMERAL, s, m -> {
            Integer value = ROMAN.get(m.group(2).toLowerCase());
            return value == null ? m.group() : m.group(1) + " " + card(value);
        });
    }

    private static String numbers(String s) {
        s = MINUS.matcher(s).replaceAll("minus $1");
        return replace(NUMBER, s, m -> {
            String token = m.group();
            if (!token.contains(",") && FOUR_DIGITS.matcher(token).matches()) {
                long value = Long.parseLong(token);
                if (value >= 1100 && value <= 2099) {
                    return year(value);
                }
            }
            return decimal(token);
        });
    }

    private static String year(long year) {
        if ((year >= 1100 && year <= 1999) || (year >= 2000 && year <= 2099)) {
            return NumberWords.year(year);
        }
        return card(year);
    }

    /** A number with optional thousands separators and decimals, as words: "2.5" -> "two point five". */
    private static String decimal(String token) {
        String plain = token.replace(",", "");
        if (plain.chars().noneMatch(Character::isDigit)) {
            return plain;
        }
        int dot = plain.indexOf('.');
        if (dot >= 0) {
            String whole = plain.substring(0, dot);
            return card(whole.isEmpty() ? 0 : parseLong(whole)) + " point " + spellDigits(plain.substring(dot + 1));
        }
        return card(parseLong(plain));
    }

    private static String spellDigits(String digits) {
        List<String> words = new ArrayList<>();
        for (int i = 0; i < digits.length(); i++) {
            int digit = Character.digit(digits.charAt(i), 10);
            if (digit >= 0) {
                words.add(NumberWords.cardinal(digit));
            }
        }
        return String.join(" ", words);
    }

    private static String card(String number) {
        return card(parseLong(number));
    }

    private static String card(long number) {
        return NumberWords.cardinal(number);
    }

    /** Numbers too long for a {@code long} are left as digits, as the reference does when spelling fails. */
    private static long parseLong(String digits) {
        String trimmed = digits.length() > 18 ? digits.substring(0, 18) : digits;
        return trimmed.isEmpty() ? 0 : Long.parseLong(trimmed);
    }

    private static String stripTrailing(String word, char c) {
        int end = word.length();
        while (end > 0 && word.charAt(end - 1) == c) {
            end--;
        }
        return word.substring(0, end);
    }

    private static String replace(Pattern pattern, String input, Function<MatchResult, String> replacement) {
        return pattern.matcher(input).replaceAll(m -> Matcher.quoteReplacement(replacement.apply(m)));
    }

    private static Map<Pattern, String> patterns(Map<String, String> table, int flags) {
        Map<Pattern, String> patterns = new LinkedHashMap<>();
        table.forEach((key, value) -> patterns.put(Pattern.compile("\\b" + Pattern.quote(key) + "\\.", flags), value));
        return patterns;
    }

    private static Map<String, String> orderedMap(String... keysAndValues) {
        Map<String, String> map = new LinkedHashMap<>();
        for (int i = 0; i < keysAndValues.length; i += 2) {
            map.put(keysAndValues[i], keysAndValues[i + 1]);
        }
        return map;
    }

    private static Map<String, Integer> orderedIntMap(Object... keysAndValues) {
        Map<String, Integer> map = new LinkedHashMap<>();
        for (int i = 0; i < keysAndValues.length; i += 2) {
            map.put((String) keysAndValues[i], (Integer) keysAndValues[i + 1]);
        }
        return map;
    }
}
