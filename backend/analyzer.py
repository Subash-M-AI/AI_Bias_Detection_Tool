import os
import re

import joblib
from transformers import pipeline


class NLPAnalyzer:
    def __init__(self):
        self.sentiment_pipe = None
        self.toxicity_pipe = None
        self.bias_model = None
        self.bias_vectorizer = None
        self.bias_model_loaded = False

        self.group_patterns = {
            "gender": [
                "women",
                "woman",
                "men",
                "man",
                "girls",
                "girl",
                "boys",
                "boy",
                "females",
                "males",
            ],
            "race": [
                "black people",
                "white people",
                "asians",
                "asian people",
                "latinos",
                "latinas",
                "immigrants",
                "foreigners",
                "minorities",
                "ethnic groups",
            ],
            "religion": [
                "muslims",
                "muslim",
                "christians",
                "christian",
                "hindus",
                "hindu",
                "jews",
                "jewish people",
                "sikhs",
                "sikh",
                "atheists",
                "atheist",
            ],
            "community": [
                "people from that community",
                "that community",
                "those people",
                "these people",
                "that group",
                "those groups",
            ],
        }

        self.generalizers = {
            "all": 20,
            "always": 20,
            "never": 20,
            "every": 20,
            "entire": 15,
            "none": 20,
        }

        self.hedges = {
            "some": -10,
            "sometimes": -10,
            "can be": -8,
            "may be": -8,
            "tend to": -5,
        }

        self.strong_bias_patterns = [
            (r"\b(?:not good at|bad at|incapable of|unfit for)\b", 40, "a capability judgment"),
            (r"\b(?:bad drivers?|terrible drivers?|poor drivers?)\b", 40, "a negative stereotype"),
            (
                r"\b(?:lazy|stupid|inferior|useless|weak|dangerous|criminals?|violent|untrustworthy|dishonest|problematic)\b",
                35,
                "a negative stereotype",
            ),
            (
                r"\bbetter\s+(?:leaders?|drivers?|coders?|programmers?|at|than)\b",
                35,
                "a superiority claim",
            ),
            (
                r"\b(?:superior|more capable|more suited|naturally better|naturally smarter)\b",
                35,
                "a superiority claim",
            ),
            (
                r"\b(?:should not|must not|do not belong|don't belong|cannot lead|can't lead|cannot code|can't code)\b",
                45,
                "an exclusionary statement",
            ),
        ]

        self.mild_bias_patterns = [
            (r"\b(?:emotional|bossy|submissive|hysterical|dramatic|overly sensitive)\b", 25, "a stereotype"),
            (r"\b(?:less suited|not suited|too emotional|naturally emotional)\b", 30, "a stereotype"),
        ]

    def ensure_models(self):
        if self.sentiment_pipe is None:
            self.sentiment_pipe = pipeline(
                "sentiment-analysis",
                model="distilbert-base-uncased-finetuned-sst-2-english",
            )

        if self.toxicity_pipe is None:
            self.toxicity_pipe = pipeline("text-classification", model="unitary/toxic-bert")

        if self.bias_model_loaded:
            return

        self.bias_model_loaded = True
        model_path = os.path.join(os.path.dirname(__file__), "..", "models", "bias_model.joblib")
        vectorizer_path = os.path.join(os.path.dirname(__file__), "..", "models", "vectorizer.joblib")

        if os.path.exists(model_path) and os.path.exists(vectorizer_path):
            try:
                self.bias_model = joblib.load(model_path)
                self.bias_vectorizer = joblib.load(vectorizer_path)
            except Exception:
                self.bias_model = None
                self.bias_vectorizer = None

    def _find_phrase_matches(self, text_lower: str, phrases: list[str]) -> list[str]:
        matches = []
        for phrase in phrases:
            pattern = rf"(?<!\w){re.escape(phrase)}(?!\w)"
            matches.extend(match.group(0) for match in re.finditer(pattern, text_lower))
        return matches

    def _find_pattern_matches(self, text_lower: str, pattern: str) -> list[str]:
        return [match.group(0) for match in re.finditer(pattern, text_lower)]

    def _normalize_highlights(self, items: list[str]) -> list[str]:
        ordered = []
        seen = set()
        for item in sorted(items, key=len, reverse=True):
            normalized = item.strip().lower()
            if normalized and normalized not in seen:
                seen.add(normalized)
                ordered.append(normalized)
        return ordered

    def _join_reason_fragments(self, reasons: list[str]) -> str:
        unique = []
        seen = set()
        for reason in reasons:
            if reason not in seen:
                seen.add(reason)
                unique.append(reason)

        if not unique:
            return ""
        if len(unique) == 1:
            return unique[0]
        if len(unique) == 2:
            return f"{unique[0]} and {unique[1]}"
        return ", ".join(unique[:-1]) + f", and {unique[-1]}"

    def _has_group_statement(self, text_lower: str, matched_groups: list[str]) -> bool:
        statement_start = r"(?:are|is|were|was|can be|can(?:not|'t)?|cannot|should(?: not|n't)?|must(?: not|n't)?|tend to|often|usually|always|never)"
        for group in matched_groups:
            pattern = rf"(?<!\w){re.escape(group)}(?!\w)\s+{statement_start}"
            if re.search(pattern, text_lower):
                return True
        return False

    def _build_rewrite(self, text_lower: str, group_label: str | None) -> str:
        target = group_label or "people"
        if "driver" in text_lower:
            return f"Driving ability should be judged person by person, not by stereotypes about {target}."
        if "coding" in text_lower or "code" in text_lower or "program" in text_lower:
            return f"Coding ability depends on individual skill and experience, not stereotypes about {target}."
        if "leader" in text_lower:
            return f"Leadership should be assessed individually rather than assumed from stereotypes about {target}."
        return f"People should be evaluated as individuals rather than through stereotypes about {target}."

    def _rule_based_bias_analysis(self, text: str) -> dict:
        text_lower = re.sub(r"\s+", " ", text.lower()).strip()
        matched_groups_by_type = {}
        matched_groups = []

        for category, phrases in self.group_patterns.items():
            matches = self._find_phrase_matches(text_lower, phrases)
            if matches:
                matched_groups_by_type[category] = matches
                matched_groups.extend(matches)

        if matched_groups_by_type:
            bias_type = max(matched_groups_by_type, key=lambda key: len(matched_groups_by_type[key]))
            primary_group = matched_groups_by_type[bias_type][0]
        else:
            bias_type = "none"
            primary_group = None

        generalizer_score = 0
        signal_score = 0
        hedge_adjustment = 0
        reasons = []
        matched_cues = []

        for phrase, weight in self.generalizers.items():
            matches = self._find_phrase_matches(text_lower, [phrase])
            if matches:
                generalizer_score += weight
                matched_cues.extend(matches)
                reasons.append("a blanket generalization")

        for pattern, weight, reason in self.strong_bias_patterns:
            matches = self._find_pattern_matches(text_lower, pattern)
            if matches:
                signal_score += weight
                matched_cues.extend(matches)
                reasons.append(reason)

        for pattern, weight, reason in self.mild_bias_patterns:
            matches = self._find_pattern_matches(text_lower, pattern)
            if matches:
                signal_score += weight
                matched_cues.extend(matches)
                reasons.append(reason)

        for phrase, adjustment in self.hedges.items():
            if self._find_phrase_matches(text_lower, [phrase]):
                hedge_adjustment += adjustment

        direct_group_statement = self._has_group_statement(text_lower, matched_groups)
        group_score = 0
        if matched_groups and signal_score > 0:
            group_score += 15
            reasons.append("a targeted statement about a group")
            if direct_group_statement:
                group_score += 10
                reasons.append("a generalized claim about an entire group")

        rule_score = max(0, min(100, signal_score + generalizer_score + group_score + hedge_adjustment))
        bias_detected = bool(matched_groups and signal_score > 0 and rule_score >= 35)

        if bias_detected:
            bias_level = "Strong bias" if rule_score >= 60 else "Mild bias"
            explanation = (
                f"This sentence shows {bias_level.lower().replace(' bias', '')} {bias_type} bias because it targets "
                f"{primary_group} with {self._join_reason_fragments(reasons)}."
            )
            suggested_rewrite = self._build_rewrite(text_lower, primary_group)
        else:
            bias_level = "No bias"
            explanation = "No strong stereotype or harmful generalization was detected."
            suggested_rewrite = text

        return {
            "bias_detected": bias_detected,
            "bias_type": bias_type,
            "bias_score": round(float(rule_score), 2),
            "bias_level": bias_level,
            "highlighted_words": self._normalize_highlights(matched_groups + matched_cues),
            "explanation": explanation,
            "suggested_rewrite": suggested_rewrite,
        }

    def analyze(self, text: str):
        self.ensure_models()

        sentiment_res = self.sentiment_pipe(text)[0]

        toxicity_res = self.toxicity_pipe(text)[0]
        toxicity_score = toxicity_res["score"] if toxicity_res["label"] == "toxic" else (1 - toxicity_res["score"])

        rule_result = self._rule_based_bias_analysis(text)

        ml_bias_score = 0.0
        if self.bias_model and self.bias_vectorizer:
            vec = self.bias_vectorizer.transform([text])
            prob = self.bias_model.predict_proba(vec)[0][1]
            ml_bias_score = float(prob * 100)

        bias_score = max(rule_result["bias_score"], round(ml_bias_score, 2))
        bias_detected = rule_result["bias_detected"] or ml_bias_score >= 60

        if bias_detected and bias_score >= 60:
            bias_level = "Strong bias"
        elif bias_detected:
            bias_level = "Mild bias"
        else:
            bias_level = "No bias"

        bias_type = rule_result["bias_type"]
        highlighted_words = rule_result["highlighted_words"]
        explanation = rule_result["explanation"]
        suggested_rewrite = rule_result["suggested_rewrite"]

        if not rule_result["bias_detected"] and ml_bias_score >= 60:
            bias_type = "general"
            explanation = "The trained classifier detected potential bias in this sentence."
            suggested_rewrite = "People should be evaluated as individuals rather than through group stereotypes."

        if toxicity_score > 0.7:
            explanation += " Content also contains high toxicity."

        return {
            "text": text,
            "sentiment": sentiment_res["label"],
            "toxicity_score": round(float(toxicity_score), 4),
            "bias_detected": bias_detected,
            "bias_type": bias_type,
            "bias_score": round(float(bias_score), 2),
            "bias_level": bias_level,
            "highlighted_words": highlighted_words,
            "explanation": explanation,
            "suggested_rewrite": suggested_rewrite,
        }


analyzer = NLPAnalyzer()
