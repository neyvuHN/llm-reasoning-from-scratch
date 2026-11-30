"""
Kaggle Resilience Engine for 90M Model Training.
Complies with PLAN_90M_SCALING_EXECUTION.md and Senior Review Fixes:
- Tier 1 (Local): Every 200 steps atomically writes interim checkpoint to interim_checkpoint.pt with exact batch cursor.
- Tier 2 (Cloud): Periodic background sync every 1,000 steps, and strict SYNCHRONOUS sync for State-Gate / Final checkpoints.
- Namespace Isolation: Separates Pretrain (M0) from CoT SFT (M2) to prevent accidental overwrites.
- Thread Safety & Process Exit: Provides wait_for_pending_sync() to guarantee daemon threads do not terminate mid-upload.
- Cross-Session Auto-Resume: Recovers full execution state (global_step, epoch, next_batch_idx, optimizer, scaler).
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import torch

from .checkpoint import CheckpointManager


class KaggleResilienceEngine:
    def __init__(
        self,
        local_checkpoint_dir: str = "checkpoints/pretrain_90m",
        dataset_slug: str = "llm-reasoning-90m-checkpoints",
        stage: str = "pretrain",
        interim_save_steps: int = 200,
        cloud_sync_steps: int = 1000,
        enabled: Optional[bool] = None,
        sync_in_background: bool = True,
    ):
        self.local_checkpoint_dir = local_checkpoint_dir
        self.dataset_slug = dataset_slug
        self.stage = stage  # "pretrain" or "sft_cot"
        self.interim_save_steps = interim_save_steps
        self.cloud_sync_steps = cloud_sync_steps
        self.sync_in_background = sync_in_background
        self.ckpt_manager = CheckpointManager(local_checkpoint_dir)

        # Staging directory for dataset upload
        self.staging_dir = os.path.join(local_checkpoint_dir, f"kaggle_staging_{stage}")
        os.makedirs(self.local_checkpoint_dir, exist_ok=True)
        os.makedirs(self.staging_dir, exist_ok=True)

        self.api = None
        self.username = None
        self.full_dataset_id = None
        self.has_credentials = False

        if enabled is not False:
            self._init_kaggle_api()

        self._active_sync_thread: Optional[threading.Thread] = None
        self._sync_lock = threading.Lock()

    def _init_kaggle_api(self):
        """Initializes Kaggle API credentials from Kaggle Secrets, environment variables, or ~/.kaggle/kaggle.json."""
        username = os.environ.get("KAGGLE_USERNAME")
        key = os.environ.get("KAGGLE_KEY")

        # Check Kaggle UserSecretsClient if on Kaggle
        if not username or not key:
            try:
                from kaggle_secrets import UserSecretsClient
                secrets = UserSecretsClient()
                username = secrets.get_secret("KAGGLE_USERNAME")
                key = secrets.get_secret("KAGGLE_KEY")
                if username and key:
                    os.environ["KAGGLE_USERNAME"] = username
                    os.environ["KAGGLE_KEY"] = key
                    print("[Resilience] Kaggle API credentials successfully retrieved from Kaggle Secrets.")
            except Exception:
                pass

        # Check ~/.kaggle/kaggle.json
        kaggle_json_path = os.path.expanduser("~/.kaggle/kaggle.json")
        if (not username or not key) and os.path.exists(kaggle_json_path):
            try:
                with open(kaggle_json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    username = data.get("username")
                    key = data.get("key")
                    if username and key:
                        os.environ["KAGGLE_USERNAME"] = username
                        os.environ["KAGGLE_KEY"] = key
            except Exception:
                pass

        if username and key:
            self.username = username
            self.full_dataset_id = f"{username}/{self.dataset_slug}"
            try:
                from kaggle.api.kaggle_api_extended import KaggleApi
                api = KaggleApi()
                api.authenticate()
                self.api = api
                self.has_credentials = True
                print(f"[Resilience] Kaggle API authenticated successfully for user: {username}.")
                print(f"[Resilience] Target Cloud Dataset: {self.full_dataset_id} | Stage: {self.stage}")
            except Exception as e:
                print(f"[Resilience Warning] Failed to initialize Kaggle API client: {e}. Cloud sync disabled.")
                self.has_credentials = False
        else:
            print("[Resilience Notice] No Kaggle API credentials found. Tier 1 local checkpoints active; Tier 2 cloud sync disabled.")
            self.has_credentials = False

    def ensure_dataset_exists(self):
        """Ensures the target Kaggle Dataset exists. Creates it if not present."""
        if not self.has_credentials or self.api is None:
            return

        try:
            datasets = self.api.dataset_list(user=self.username, search=self.dataset_slug)
            exists = any(d.ref.endswith(self.dataset_slug) for d in datasets)

            meta_path = os.path.join(self.staging_dir, "dataset-metadata.json")
            metadata = {
                "title": f"LLM Reasoning 90M Checkpoints",
                "id": self.full_dataset_id,
                "licenses": [{"name": "CC0-1.0"}],
            }
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2)

            if not exists:
                print(f"[Resilience] Dataset {self.full_dataset_id} does not exist. Creating new dataset on Kaggle...")
                readme_path = os.path.join(self.staging_dir, "README.md")
                if not os.path.exists(readme_path):
                    with open(readme_path, "w", encoding="utf-8") as f:
                        f.write(f"# Checkpoints for 90M Model Training\nStage: {self.stage}\nInitialized at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                self.api.dataset_create_new(self.staging_dir, dir_mode="zip", quiet=False)
                print(f"[Resilience] Dataset {self.full_dataset_id} created successfully!")
            else:
                print(f"[Resilience] Verified target Kaggle Dataset: {self.full_dataset_id}")
        except Exception as e:
            print(f"[Resilience Warning] Exception during ensure_dataset_exists: {e}")

    def save_interim_checkpoint(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any],
        step: int,
        epoch: int,
        val_loss: float,
        config: Dict[str, Any],
        scaler: Optional[Any] = None,
        tokens_processed: int = 0,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Tier 1: Fast local atomic interim save every interim_save_steps (default 200).
        Explicitly preserves next_batch_idx to guarantee exact DDP resumption.
        """
        next_batch_idx = extra_meta.get("next_batch_idx", 0) if extra_meta else 0

        path = self.ckpt_manager.save_checkpoint(
            filename="interim_checkpoint.pt",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            step=step,
            epoch=epoch,
            val_loss=val_loss,
            config=config,
            scaler=scaler,
            tokens_processed=tokens_processed,
            next_batch_idx=next_batch_idx,
            extra_meta=extra_meta,
        )

        latest_path = os.path.join(self.local_checkpoint_dir, "latest.pt")
        try:
            shutil.copyfile(path, latest_path)
        except Exception:
            pass

        return path

    def clean_disk_space_if_low(self, min_free_gb: float = 3.5):
        """Ensures sufficient disk space before creating large checkpoints (prevents iostream error)."""
        try:
            total, used, free = shutil.disk_usage(self.local_checkpoint_dir)
            free_gb = free / (1024**3)
            if free_gb < min_free_gb:
                print(f"[Resilience Disk Safety] Free disk space is low ({free_gb:.2f} GB < {min_free_gb} GB). Pruning old checkpoints and staging cache...")
                # 1. Prune staging files
                for f in glob.glob(os.path.join(self.staging_dir, "*.pt")):
                    try:
                        os.remove(f)
                    except Exception:
                        pass
                # 2. Prune old step checkpoints keeping at most 1
                self._rotate_checkpoints(max_keep=1)
                # 3. Clean any orphaned .tmp files from prior interrupted saves
                for tmp_f in glob.glob(os.path.join(self.local_checkpoint_dir, "*.tmp")):
                    try:
                        os.remove(tmp_f)
                    except Exception:
                        pass
        except Exception as e:
            print(f"[Resilience Disk Safety Warning] Disk check encountered non-fatal error: {e}")

    def save_and_sync_checkpoint(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any],
        step: int,
        epoch: int,
        val_loss: float,
        config: Dict[str, Any],
        scaler: Optional[Any] = None,
        tokens_processed: int = 0,
        is_best: bool = False,
        force_synchronous: bool = False,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Tier 2: Periodic full save & Cloud Sync every cloud_sync_steps or on Best Val Loss.
        Namespaces filenames by stage (M0 pretrain vs M2 SFT) to prevent overwriting.
        """
        # Ensure free disk space before attempting to serialize 1.1GB checkpoint
        self.clean_disk_space_if_low(min_free_gb=3.5)

        next_batch_idx = extra_meta.get("next_batch_idx", 0) if extra_meta else 0

        # Namespaced filenames
        step_filename = f"checkpoint_{self.stage}_step_{step}.pt"
        step_path = self.ckpt_manager.save_checkpoint(
            filename=step_filename,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            step=step,
            epoch=epoch,
            val_loss=val_loss,
            config=config,
            scaler=scaler,
            tokens_processed=tokens_processed,
            next_batch_idx=next_batch_idx,
            extra_meta=extra_meta,
        )

        weights_filename = f"weights_{self.stage}_step_{step}.pt"
        self.ckpt_manager.save_weights_only(
            filename=weights_filename,
            model=model,
            config=config,
            extra_meta={"step": step, "stage": self.stage, "val_loss": val_loss, "tokens_processed": tokens_processed},
        )

        # Designated best checkpoints
        best_filename = "best_m0_90m.pt" if self.stage == "pretrain" else "best_m2_90m.pt"
        best_weights_filename = "best_m0_90m_weights.pt" if self.stage == "pretrain" else "best_m2_90m_weights.pt"

        if is_best:
            self.ckpt_manager.save_checkpoint(
                filename=best_filename,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                step=step,
                epoch=epoch,
                val_loss=val_loss,
                config=config,
                scaler=scaler,
                tokens_processed=tokens_processed,
                next_batch_idx=next_batch_idx,
                extra_meta=extra_meta,
            )
            self.ckpt_manager.save_weights_only(
                filename=best_weights_filename,
                model=model,
                config=config,
                extra_meta={"step": step, "stage": self.stage, "val_loss": val_loss, "tokens_processed": tokens_processed},
            )
            print(f"⭐ [Resilience] Saved BEST {self.stage} checkpoint: {best_filename} & {best_weights_filename} (Val Loss: {val_loss:.4f})")

        # Maintain latest.pt
        latest_path = os.path.join(self.local_checkpoint_dir, "latest.pt")
        try:
            shutil.copyfile(step_path, latest_path)
        except Exception:
            pass

        # Rotate older numbered checkpoints to prevent filling Kaggle disk (20GB limit)
        self._rotate_checkpoints(max_keep=2)

        # Cloud Sync Execution
        if self.has_credentials and self.api is not None:
            version_note = f"[{self.stage.upper()}] Step {step} | Loss: {val_loss:.4f} | Tokens: {tokens_processed / 1e6:.1f}M"
            if is_best:
                version_note += " (BEST)"

            if force_synchronous or not self.sync_in_background:
                # Synchronous: wait for any pending upload, then push synchronously
                self.wait_for_pending_sync(timeout=300)
                self._push_to_kaggle_dataset(step, step_path, is_best, version_note)
            else:
                # Non-blocking background sync: never stall DDP training ranks
                if self._active_sync_thread is not None and self._active_sync_thread.is_alive():
                    print("[Resilience] Prior cloud sync in progress; skipping intermediate sync to maintain DDP throughput.")
                else:
                    t = threading.Thread(
                        target=self._push_to_kaggle_dataset,
                        args=(step, step_path, is_best, version_note),
                        daemon=False,  # Non-daemon so main thread exit won't abruptly kill active I/O
                    )
                    self._active_sync_thread = t
                    t.start()

        return step_path

    def _rotate_checkpoints(self, max_keep: int = 1):
        """Rotates out old numbered step checkpoints to prevent filling Kaggle disk (20GB limit)."""
        pattern = os.path.join(self.local_checkpoint_dir, f"checkpoint_{self.stage}_step_*.pt")
        ckpts = glob.glob(pattern)
        if len(ckpts) > max_keep:
            def extract_step(path):
                try:
                    return int(os.path.basename(path).split("_step_")[-1].replace(".pt", ""))
                except Exception:
                    return 0
            ckpts.sort(key=extract_step)
            for old_ckpt in ckpts[:-max_keep]:
                try:
                    os.remove(old_ckpt)
                    old_weights = old_ckpt.replace(f"checkpoint_{self.stage}_step_", f"weights_{self.stage}_step_")
                    if os.path.exists(old_weights):
                        os.remove(old_weights)
                except Exception:
                    pass

    def wait_for_pending_sync(self, timeout: float = 300) -> bool:
        """Blocks until any in-flight cloud sync thread finishes."""
        if self._active_sync_thread is not None and self._active_sync_thread.is_alive():
            print(f"[Resilience] Waiting for pending cloud upload to finish (timeout={timeout}s)...")
            self._active_sync_thread.join(timeout=timeout)
            if self._active_sync_thread.is_alive():
                print("[Resilience Warning] Background sync thread still running after timeout.")
                return False
            print("[Resilience] In-flight cloud sync finished.")
        return True

    def _push_to_kaggle_dataset(
        self,
        step: int,
        checkpoint_path: str,
        is_best: bool,
        version_notes: str,
    ):
        """Pushes current checkpoint state to Kaggle Dataset via API under thread lock."""
        with self._sync_lock:
            try:
                print(f"[Resilience Cloud Sync] Packaging version for {self.stage} step {step}...")
                os.makedirs(self.staging_dir, exist_ok=True)

                meta_path = os.path.join(self.staging_dir, "dataset-metadata.json")
                if not os.path.exists(meta_path):
                    metadata = {
                        "title": "LLM Reasoning 90M Checkpoints",
                        "id": self.full_dataset_id,
                        "licenses": [{"name": "CC0-1.0"}],
                    }
                    with open(meta_path, "w", encoding="utf-8") as f:
                        json.dump(metadata, f, indent=2)

                # Staging latest
                shutil.copyfile(checkpoint_path, os.path.join(self.staging_dir, "latest.pt"))

                # Staging best
                if is_best:
                    best_name = "best_m0_90m.pt" if self.stage == "pretrain" else "best_m2_90m.pt"
                    shutil.copyfile(checkpoint_path, os.path.join(self.staging_dir, best_name))

                # Also copy weights-only checkpoint to staging for lightweight downloading
                weights_name = "best_m0_90m_weights.pt" if self.stage == "pretrain" else "best_m2_90m_weights.pt"
                local_weights_path = os.path.join(self.local_checkpoint_dir, weights_name)
                if os.path.exists(local_weights_path):
                    shutil.copyfile(local_weights_path, os.path.join(self.staging_dir, weights_name))

                status_manifest = {
                    "stage": self.stage,
                    "step": step,
                    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "version_notes": version_notes,
                }
                with open(os.path.join(self.staging_dir, "status.json"), "w", encoding="utf-8") as f:
                    json.dump(status_manifest, f, indent=2)

                # Push via Kaggle API
                self.api.dataset_create_version(
                    self.staging_dir,
                    version_notes=version_notes,
                    dir_mode="zip",
                    quiet=False,
                )
                print(f"☁️ [Resilience Cloud Sync] Successfully uploaded version: {version_notes} to {self.full_dataset_id}!")
            except Exception as e:
                print(f"[Resilience Cloud Sync Warning] Failed to push to Kaggle Dataset ({e}). Local checkpoint remains safe.")
            finally:
                # Clean up staging heavy checkpoints to keep disk usage lean (< 50MB instead of 2.5GB)
                for f in glob.glob(os.path.join(self.staging_dir, "*.pt")):
                    try:
                        os.remove(f)
                    except Exception:
                        pass

    def find_auto_resume_checkpoint(self, target_checkpoint: Optional[str] = None) -> Optional[str]:
        """
        Multi-tier search for the latest checkpoint:
        1. Local working directory
        2. /kaggle/input mounted datasets
        3. Kaggle API remote dataset download
        """
        print(f"[Resilience Auto-Resume] Searching for checkpoint (Stage: {self.stage}, Target: {target_checkpoint or 'latest'})...")

        preferred_names = [target_checkpoint] if target_checkpoint else [
            "latest.pt",
            "best_m0_90m.pt" if self.stage == "pretrain" else "best_m2_90m.pt",
            "interim_checkpoint.pt",
        ]

        # 1. Local working directory
        for name in preferred_names:
            if not name:
                continue
            p = os.path.join(self.local_checkpoint_dir, name)
            if os.path.exists(p) and os.path.getsize(p) > 1024:
                print(f"[Resilience Auto-Resume] Found local checkpoint: {p}")
                return p

        # Check numbered step checkpoints
        step_ckpts = glob.glob(os.path.join(self.local_checkpoint_dir, f"checkpoint_{self.stage}_step_*.pt"))
        if not step_ckpts:
            step_ckpts = glob.glob(os.path.join(self.local_checkpoint_dir, "checkpoint_step_*.pt"))
        if step_ckpts:
            step_ckpts.sort(key=lambda x: int(os.path.basename(x).split("_")[-1].replace(".pt", "")), reverse=True)
            print(f"[Resilience Auto-Resume] Found latest step checkpoint locally: {step_ckpts[0]}")
            return step_ckpts[0]

        # 2. Check /kaggle/input directories
        kaggle_input_roots = [
            "/kaggle/input/llm-reasoning-90m-checkpoints",
            f"/kaggle/input/{self.dataset_slug}",
        ]
        if os.path.exists("/kaggle/input"):
            kaggle_input_roots.extend(glob.glob("/kaggle/input/*90m-checkpoints*"))

        for root in kaggle_input_roots:
            if os.path.isdir(root):
                for name in preferred_names:
                    if not name:
                        continue
                    p = os.path.join(root, name)
                    if os.path.exists(p) and os.path.getsize(p) > 1024:
                        print(f"[Resilience Auto-Resume] Found checkpoint in Kaggle Input: {p}")
                        return p

                step_files = glob.glob(os.path.join(root, f"checkpoint_{self.stage}_step_*.pt"))
                if not step_files:
                    step_files = glob.glob(os.path.join(root, "checkpoint_step_*.pt"))
                if step_files:
                    step_files.sort(key=lambda x: int(os.path.basename(x).split("_")[-1].replace(".pt", "")), reverse=True)
                    print(f"[Resilience Auto-Resume] Found checkpoint in Kaggle Input: {step_files[0]}")
                    return step_files[0]

        # 3. Check Kaggle API remote download
        if self.has_credentials and self.api is not None and self.full_dataset_id:
            try:
                print(f"[Resilience Auto-Resume] Querying Kaggle API for remote dataset {self.full_dataset_id}...")
                download_dir = os.path.join(self.local_checkpoint_dir, "downloaded_remote_checkpoint")
                os.makedirs(download_dir, exist_ok=True)
                self.api.dataset_download_files(self.full_dataset_id, path=download_dir, unzip=True)

                for name in preferred_names:
                    if not name:
                        continue
                    p = os.path.join(download_dir, name)
                    if os.path.exists(p) and os.path.getsize(p) > 1024:
                        print(f"☁️ [Resilience Auto-Resume] Successfully downloaded remote checkpoint: {p}")
                        return p

                step_files = glob.glob(os.path.join(download_dir, f"checkpoint_{self.stage}_step_*.pt"))
                if not step_files:
                    step_files = glob.glob(os.path.join(download_dir, "checkpoint_step_*.pt"))
                if step_files:
                    step_files.sort(key=lambda x: int(os.path.basename(x).split("_")[-1].replace(".pt", "")), reverse=True)
                    print(f"☁️ [Resilience Auto-Resume] Downloaded latest step checkpoint: {step_files[0]}")
                    return step_files[0]
            except Exception as e:
                print(f"[Resilience Auto-Resume] Remote dataset download exception: {e}")

        print(f"[Resilience Auto-Resume] No existing checkpoint found for stage {self.stage}.")
        return None
