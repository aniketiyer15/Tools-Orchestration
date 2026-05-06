from typing import Any, Dict, List

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from localization import parse_batch_attributions, summarize_attributions


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32

GEN_MODEL_ID = "google/medgemma-1.5-4b-it"

TARGET_FIELDS = [
    "Tumor Type",
    "Tumor Grade",
    "Mitotic Activity",
    "Necrosis",
    "Tumor-to-Stroma Ratio",
    "Surrounding Epithelium",
    "Lymphovascular Invasion",
    "Peritumoral Invasion",
]


class SlideSummarizer:
    def __init__(
        self,
        model_id: str = GEN_MODEL_ID,
        model: Any = None,
        processor: Any = None,
    ):
        if model is not None and processor is not None:
            self.model = model
            self.processor = processor
        else:
            self.processor = AutoProcessor.from_pretrained(model_id)
            self.model = AutoModelForImageTextToText.from_pretrained(
                model_id,
                torch_dtype=DTYPE,
                device_map="auto" if torch.cuda.is_available() else None,
            )
            if not torch.cuda.is_available():
                self.model = self.model.to(DEVICE)
            self.model.eval()

    def build_prompt(self, batch_outputs: List[Dict]) -> str:
        attributions = parse_batch_attributions(batch_outputs)
        aggregated = summarize_attributions(attributions)

        field_blocks = []
        for field in TARGET_FIELDS:
            agg = aggregated.get(field)
            if not agg:
                field_blocks.append(f"### {field}\nConsensus: Not assessed\n")
                continue

            all_votes = (
                ", ".join(agg.get("normalized_assessments", agg["all_assessments"]))
                if agg["all_assessments"]
                else "none"
            )
            evidence = (
                "; ".join(agg["evidence_samples"]) if agg["evidence_samples"] else "none"
            )
            patches = (
                ", ".join(agg["supporting_patches"])
                if agg["supporting_patches"]
                else "none"
            )
            field_blocks.append(
                f"### {field}\n"
                f"Consensus: {agg['consensus_assessment']}\n"
                f"All batch votes: {all_votes}\n"
                f"Min confidence: {agg['min_confidence']}\n"
                f"Supporting patches: {patches}\n"
                f"Evidence samples: {evidence}\n"
            )

        aggregated_text = "\n".join(field_blocks)

        return (
            "You are producing a final slide-level pathology report for an "
            "oropharyngeal histology slide.\n"
            "The following section shows per-field aggregated findings from "
            "multiple patch batches.\n"
            "Each field includes the majority-vote consensus, all individual "
            "batch assessments, and supporting evidence.\n"
            "Interpret the findings in the context of oropharyngeal pathology.\n"
            "If batch votes are conflicting or non-definitive, write Indeterminate "
            "rather than forcing a diagnosis.\n"
            "Do not report multiple incompatible tumor types as co-existing unless "
            "there is explicit evidence for mixed histology.\n"
            "Do not infer tumor size, tumor extension, margin status, nodes "
            "examined, nodes involved, pT stage, or pN stage.\n\n"
            f"Aggregated findings:\n{aggregated_text}\n\n"
            f"For each of these fields: {', '.join(TARGET_FIELDS)}.\n"
            "Output:\n"
            "Assessment:\n"
            "Supporting evidence:\n"
            "Confidence:\n"
            "Heterogeneity:\n"
        )

    def summarize(self, slide_id: str, batch_outputs: List[Dict]) -> str:
        prompt = self.build_prompt(batch_outputs)
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]

        prompt_text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        inputs = self.processor(
            text=[prompt_text],
            return_tensors="pt",
            padding=True,
        )

        model_device = next(self.model.parameters()).device
        inputs = {key: value.to(model_device) for key, value in inputs.items()}

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=3000,
                do_sample=False,
                use_cache=True,
            )

        input_length = inputs["input_ids"].shape[1]
        generated_tokens = outputs[:, input_length:]
        raw = self.processor.batch_decode(
            generated_tokens, skip_special_tokens=True
        )[0].strip()
        return self._normalize_report(raw)

    @staticmethod
    def _normalize_report(text: str) -> str:
        import re

        text = text.replace("*", "")
        for header in (
            "Assessment:",
            "Supporting evidence:",
            "Confidence:",
            "Heterogeneity:",
        ):
            text = re.sub(rf"(?<!\n)({re.escape(header)})", r"\n\n\1", text)
        for field in (
            "Tumor Type:",
            "Tumor Grade:",
            "Mitotic Activity:",
            "Necrosis:",
            "Tumor-to-Stroma Ratio:",
            "Surrounding Epithelium:",
            "Lymphovascular Invasion:",
            "Peritumoral Invasion:",
        ):
            text = re.sub(rf"(?<!\n)({re.escape(field)})", r"\n  \1", text)
        for extra in (
            "Interpretation",
            "Important Considerations",
            "Disclaimer",
            "Note:",
            "Summary:",
            "Conclusion:",
            "Additional",
            "Interpretation in Context",
        ):
            text = re.sub(rf"(?<!\n)({re.escape(extra)})", r"\n\n\1", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()
