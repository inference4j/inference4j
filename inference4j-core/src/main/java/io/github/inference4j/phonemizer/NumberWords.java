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

import java.math.BigDecimal;
import java.util.Map;

/**
 * Spells numbers as English words, the way the reference front end (Python {@code num2words}, English) does:
 * {@code "and"} after hundreds and before a final part under one hundred, commas between larger groups,
 * hyphens inside tens ({@code 1234 -> "one thousand, two hundred and thirty-four"}).
 */
final class NumberWords {

    private static final String[] UNITS = {
            "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
            "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"
    };
    private static final String[] TENS = {
            "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"
    };
    private static final long[] SCALES = {
            1_000_000_000_000_000_000L, 1_000_000_000_000_000L, 1_000_000_000_000L, 1_000_000_000L, 1_000_000L,
            1_000L, 100L
    };
    private static final String[] SCALE_NAMES = {
            "quintillion", "quadrillion", "trillion", "billion", "million", "thousand", "hundred"
    };
    private static final Map<String, String> IRREGULAR_ORDINALS = Map.ofEntries(
            Map.entry("one", "first"), Map.entry("two", "second"), Map.entry("three", "third"),
            Map.entry("four", "fourth"), Map.entry("five", "fifth"), Map.entry("six", "sixth"),
            Map.entry("seven", "seventh"), Map.entry("eight", "eighth"), Map.entry("nine", "ninth"),
            Map.entry("ten", "tenth"), Map.entry("eleven", "eleventh"), Map.entry("twelve", "twelfth"));

    private NumberWords() {
    }

    /** {@code 68500 -> "sixty-eight thousand, five hundred"}; negative numbers start with {@code "minus"}. */
    static String cardinal(long n) {
        if (n < 0) {
            return "minus " + cardinal(-n);
        }
        if (n < 20) {
            return UNITS[(int) n];
        }
        if (n < 100) {
            String tens = TENS[(int) (n / 10)];
            return n % 10 == 0 ? tens : tens + "-" + UNITS[(int) (n % 10)];
        }
        for (int i = 0; i < SCALES.length; i++) {
            long scale = SCALES[i];
            if (n >= scale) {
                long count = n / scale;
                long rest = n % scale;
                String head = cardinal(count) + " " + SCALE_NAMES[i];
                if (rest == 0) {
                    return head;
                }
                return head + (rest < 100 ? " and " : ", ") + cardinal(rest);
            }
        }
        throw new IllegalStateException("unreachable: " + n);
    }

    /** {@code 21 -> "twenty-first"}, {@code 100 -> "one hundredth"}. */
    static String ordinal(long n) {
        String cardinal = cardinal(n);
        int space = cardinal.lastIndexOf(' ');
        int hyphen = cardinal.lastIndexOf('-');
        int cut = Math.max(space, hyphen) + 1;
        String last = cardinal.substring(cut);
        String irregular = IRREGULAR_ORDINALS.get(last);
        String ordinal;
        if (irregular != null) {
            ordinal = irregular;
        } else if (last.endsWith("y")) {
            ordinal = last.substring(0, last.length() - 1) + "ieth";
        } else {
            ordinal = last + "th";
        }
        return cardinal.substring(0, cut) + ordinal;
    }

    /**
     * A year as spoken: {@code 1999 -> "nineteen ninety-nine"}, {@code 1905 -> "nineteen oh-five"},
     * {@code 1900 -> "nineteen hundred"}; years such as 2000, 2005 or 0042 are read as cardinals.
     */
    static String year(long n) {
        long value = Math.abs(n);
        long high = value / 100;
        long low = value % 100;
        String text;
        if (high == 0 || (high % 10 == 0 && low < 10) || high >= 100) {
            text = cardinal(value);
        } else if (low == 0) {
            text = cardinal(high) + " hundred";
        } else if (low < 10) {
            text = cardinal(high) + " oh-" + cardinal(low);
        } else {
            text = cardinal(high) + " " + cardinal(low);
        }
        return n < 0 ? text + " BC" : text;
    }

    /** A decimal number: {@code "3.14" -> "three point one four"}; integral values are read as cardinals. */
    static String decimal(String number) {
        BigDecimal value = new BigDecimal(number).stripTrailingZeros();
        if (value.scale() <= 0) {
            return cardinal(value.longValueExact());
        }
        String plain = value.abs().toPlainString();
        int dot = plain.indexOf('.');
        StringBuilder out = new StringBuilder();
        if (value.signum() < 0 && value.abs().compareTo(BigDecimal.ONE) >= 0) {
            out.append("minus ");
        }
        out.append(cardinal(Long.parseLong(plain.substring(0, dot)))).append(" point");
        for (int i = dot + 1; i < plain.length(); i++) {
            out.append(' ').append(UNITS[plain.charAt(i) - '0']);
        }
        return out.toString();
    }
}
