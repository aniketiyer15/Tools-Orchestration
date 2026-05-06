import os
import re
from typing import Dict, List

import numpy as np
import torch
from PIL import Image
from sklearn.cluster import KMeans
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32

GEN_MODEL_ID = "google/medgemma-1.5-4b-it"
PATCH_BATCH_SIZE = 3
MAX_NEW_TOKENS = 700
N_REPRESENTATIVE_PATCHES = 15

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


def load_rgb_image(path: str) -> Image.Image:
    with Image.open(path) as img:
        return img.convert("RGB")


class PatchBatchInferencer:
    def __init__(self, model_id: str = GEN_MODEL_ID):
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            torch_dtype=DTYPE,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        if not torch.cuda.is_available():
            self.model = self.model.to(DEVICE)
        self.model.eval()

    def extract_patch_embeddings(self, patch_paths: List[str]) -> np.ndarray:
        """
        Extract vision embeddings for all patches using MedGemma's vision tower.
        """
        embeddings = []
        model_device = next(self.model.parameters()).device

        dummy_messages = [{"role": "user", "content": [{"type": "image"}]}]
        dummy_prompt = self.processor.apply_chat_template(
            dummy_messages, tokenize=False, add_generation_prompt=False
        )

        for path in tqdm(patch_paths, desc="Extracting embeddings"):
            image = load_rgb_image(path)
            inputs = self.processor(
                text=[dummy_prompt],
                images=[[image]],
                return_tensors="pt",
            )
            pixel_values = inputs["pixel_values"].to(model_device).to(DTYPE)

            with torch.no_grad():
                vision_outputs = self.model.model.vision_tower(pixel_values)
                emb = vision_outputs.last_hidden_state.mean(dim=1)

            embeddings.append(emb.cpu().float().numpy())

        return np.vstack(embeddings)

    def select_representative_patches(
        self,
        patch_paths: List[str],
        n_clusters: int = N_REPRESENTATIVE_PATCHES,
    ) -> List[str]:
        """
        Cluster all patches by MedSigLIP embedding and return the patch closest
        to each cluster centroid.
        """
        if len(patch_paths) <= n_clusters:
            return patch_paths

        embeddings = self.extract_patch_embeddings(patch_paths)

        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
        kmeans.fit(embeddings)

        selected = []
        for cluster_id in range(n_clusters):
            cluster_indices = np.where(kmeans.labels_ == cluster_id)[0]
            centroid = kmeans.cluster_centers_[cluster_id]
            distances = np.linalg.norm(
                embeddings[cluster_indices] - centroid, axis=1
            )
            closest = cluster_indices[np.argmin(distances)]
            selected.append(patch_paths[closest])

        return selected

    def build_messages(self, slide_id: str, patch_names: List[str]) -> List[Dict]:
        types = sorted({name.split("_")[0] for name in patch_names})
        spatial_hint = (
            f" These patches are from the {'/'.join(types)} region of the slide."
            if types
            else ""
        )

        content = [{"type": "image"} for _ in patch_names]
        patch_list = ", ".join(patch_names)
        content.append(
            {
                "type": "text",
                "text": (
                    "You are an expert pathologist reviewing patches from an "
                    f"oropharyngeal histology slide.{spatial_hint}\n"
                    f"The images correspond to these patches in order: {patch_list}.\n"
                    "Interpret the images in the context of oropharyngeal pathology.\n"
                    "For Tumor Type, first consider whether the overall morphology is "
                    "most consistent with squamous cell carcinoma.\n"
                    "Do not force a squamous diagnosis if the evidence is insufficient.\n"
                    "Assess only what is directly visible in the images.\n"
                    "If tumor type cannot be determined confidently, write "
                    "Indeterminate rather than guessing.\n"
                    "Do not infer tumor size, tumor extension, margin status, "
                    "nodes examined, nodes involved, pT stage, or pN stage.\n"
                    f"Evaluate each of the following fields: {', '.join(TARGET_FIELDS)}.\n\n"
                    "For each field use EXACTLY this format (including the ### header):\n"
                    "### [Field Name]\n"
                    "Assessment: your finding here\n"
                    f"Supporting patches: list filenames from [{patch_list}] that show "
                    "this finding, or none\n"
                    "Evidence: morphologic description limited to visible features\n"
                    "Confidence: High or Medium or Low\n"
                ),
            }
        )
        return [{"role": "user", "content": content}]

    def run_batch(
        self, slide_id: str, patch_paths: List[str], batch_index: int
    ) -> Dict:
        patch_names = [os.path.basename(p) for p in patch_paths]
        images = [load_rgb_image(p) for p in patch_paths]
        messages = self.build_messages(slide_id, patch_names)

        prompt_text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        inputs = self.processor(
            text=[prompt_text],
            images=[images],
            return_tensors="pt",
            padding=True,
        )

        model_device = next(self.model.parameters()).device
        inputs = {k: v.to(model_device) for k, v in inputs.items()}
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(DTYPE)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                use_cache=True,
            )

        input_length = inputs["input_ids"].shape[1]
        generated_tokens = outputs[:, input_length:]
        batch_report = self.processor.batch_decode(
            generated_tokens, skip_special_tokens=True
        )[0].strip()

        quality_warning = self._check_batch_quality(batch_report)

        result = {
            "slide_id": slide_id,
            "batch_index": batch_index,
            "patches": patch_names,
            "batch_report": batch_report,
        }
        if quality_warning:
            result["quality_warning"] = quality_warning
            print(f"  [QUALITY] Batch {batch_index}: {quality_warning}")
        return result

    @staticmethod
    def _check_batch_quality(report: str) -> str:
        """
        Detect low-quality responses where evidence fields are repeated verbatim.
        """
        evidence_re = re.compile(
            r"Evidence:\s*(?P<val>.*?)(?=Assessment:|Supporting patches:|Evidence:|Confidence:|###|\Z)",
            re.DOTALL | re.IGNORECASE,
        )
        evidences = [m.group("val").strip() for m in evidence_re.finditer(report)]
        if len(evidences) >= 3 and len(set(evidences)) == 1:
            return (
                f"All {len(evidences)} evidence fields are identical: "
                f"\"{evidences[0][:80]}...\""
            )
        return ""

    def run_slide(
        self,
        slide_dir: str,
        batch_size: int = PATCH_BATCH_SIZE,
        n_representative: int = N_REPRESENTATIVE_PATCHES,
    ) -> List[Dict]:
        slide_id = os.path.basename(slide_dir.rstrip("/\\"))
        patch_paths = sorted(
            [
                os.path.join(slide_dir, name)
                for name in os.listdir(slide_dir)
                if name.endswith(".png")
            ]
        )

        if not patch_paths:
            return []

        print(
            f"[{slide_id}] {len(patch_paths)} patches found. "
            f"Clustering to {n_representative} representatives..."
        )
        representative_paths = self.select_representative_patches(
            patch_paths, n_representative
        )
        print(
            f"[{slide_id}] Running inference on {len(representative_paths)} "
            f"representative patches ({batch_size} per batch)."
        )

        results = []
        for batch_index, offset in enumerate(
            range(0, len(representative_paths), batch_size), start=1
        ):
            batch_paths = representative_paths[offset : offset + batch_size]
            results.append(self.run_batch(slide_id, batch_paths, batch_index))

        return results
