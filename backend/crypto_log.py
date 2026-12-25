"""Cryptographic manifest signing, privacy commitments, and append-only Merkle transparency log."""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

MANIFEST_PNG_KEY = "ProofAnchorManifest"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def generate_keypair() -> tuple[Ed25519PrivateKey, str, str]:
    """Generate an Ed25519 keypair, returning (private_key, pubkey_b64, did_key)."""
    priv = Ed25519PrivateKey.generate()
    pub_raw = priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    pub_b64 = base64.urlsafe_b64encode(pub_raw).decode("ascii").rstrip("=")
    did = f"did:key:zEd{pub_b64[:24]}"
    return priv, pub_b64, did


def sign_bytes(priv: Ed25519PrivateKey, data: bytes) -> str:
    sig = priv.sign(data)
    return base64.b64encode(sig).decode("ascii")


def verify_sig(pub_b64: str, data: bytes, sig_b64: str) -> bool:
    try:
        padded_pub = pub_b64 + "=" * (-len(pub_b64) % 4)
        pub_raw = base64.urlsafe_b64decode(padded_pub)
        pub = Ed25519PublicKey.from_public_bytes(pub_raw)
        sig = base64.b64decode(sig_b64)
        pub.verify(sig, data)
        return True
    except (InvalidSignature, ValueError, TypeError):
        return False


def make_commitment(value: str, salt: str | None = None) -> tuple[str, str]:
    """Salted SHA-256 commitment for privacy-preserving selective disclosure."""
    salt_hex = salt or secrets.token_hex(16)
    commitment = sha256_str(f"{salt_hex}:{value.strip().lower()}")
    return commitment, salt_hex


def verify_commitment(commitment: str, value: str, salt: str) -> bool:
    expected = sha256_str(f"{salt}:{value.strip().lower()}")
    return secrets.compare_digest(expected, commitment)


class ProvenanceStore:
    """SQLite-backed provenance registry + append-only hash-chained transparency log."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.server_priv, self.server_pub_b64, self.server_did = self._load_or_create_server_key()
        self._init_db()

    def _load_or_create_server_key(self) -> tuple[Ed25519PrivateKey, str, str]:
        key_file = self.db_path.parent / "server_log_ed25519.key"
        if key_file.exists():
            raw = key_file.read_bytes()
            priv = Ed25519PrivateKey.from_private_bytes(raw)
        else:
            priv = Ed25519PrivateKey.generate()
            raw = priv.private_bytes(
                encoding=serialization.Encoding.Raw,
                format=serialization.PrivateFormat.Raw,
                encryption_algorithm=serialization.NoEncryption(),
            )
            key_file.write_bytes(raw)
        pub_raw = priv.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        pub_b64 = base64.urlsafe_b64encode(pub_raw).decode("ascii").rstrip("=")
        return priv, pub_b64, f"did:key:zLog{pub_b64[:20]}"

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS records (
                    manifest_id TEXT PRIMARY KEY,
                    watermark_id INTEGER UNIQUE,
                    action TEXT NOT NULL,
                    parent_manifest_id TEXT,
                    display_label TEXT NOT NULL,
                    trust_tier TEXT NOT NULL,
                    creator_did TEXT NOT NULL,
                    creator_pub_b64 TEXT NOT NULL,
                    hard_sha256 TEXT,
                    phash TEXT NOT NULL,
                    dhash TEXT NOT NULL,
                    global_vec_json TEXT NOT NULL,
                    image_width INTEGER NOT NULL,
                    image_height INTEGER NOT NULL,
                    reference_path TEXT NOT NULL,
                    features_path TEXT NOT NULL,
                    manifest_json TEXT NOT NULL,
                    disclosures_json TEXT NOT NULL,
                    log_index INTEGER NOT NULL,
                    revoked INTEGER NOT NULL DEFAULT 0,
                    revoked_reason TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS transparency_log (
                    log_index INTEGER PRIMARY KEY AUTOINCREMENT,
                    manifest_id TEXT NOT NULL,
                    leaf_hash TEXT NOT NULL,
                    prev_root TEXT NOT NULL,
                    tree_root TEXT NOT NULL,
                    timestamp_utc TEXT NOT NULL,
                    server_signature TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def create_signed_manifest(
        self,
        *,
        action: str,
        display_label: str,
        trust_tier: str,
        watermark_id: int,
        phash: str,
        dhash: str,
        global_vec: list[float],
        image_width: int,
        image_height: int,
        reference_path: str,
        features_path: str,
        parent_manifest_id: str | None = None,
        private_region: str | None = None,
        private_org: str | None = None,
        strip_exif: bool = True,
        gps_stored: bool = False,
        notes: str = "",
    ) -> dict[str, Any]:
        """Build signed manifest (pre-hard-hash, then finalized with hard_sha256 helper)."""
        manifest_id = f"pa_{uuid.uuid4().hex[:12]}"
        priv, pub_b64, did = generate_keypair()
        ts = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")

        commitments: dict[str, str] = {}
        secret_disclosures: dict[str, dict[str, str]] = {}
        if private_region:
            c_hash, salt = make_commitment(private_region)
            commitments["region_hash"] = f"sha256:{c_hash}"
            secret_disclosures["region"] = {"value": private_region, "salt": salt, "commitment": c_hash}
        if private_org:
            c_hash, salt = make_commitment(private_org)
            commitments["org_hash"] = f"sha256:{c_hash}"
            secret_disclosures["org"] = {"value": private_org, "salt": salt, "commitment": c_hash}

        unsigned_manifest = {
            "version": "1.0",
            "manifest_id": manifest_id,
            "action": action,
            "parent_manifest_id": parent_manifest_id,
            "timestamp_utc": ts,
            "notes": notes,
            "creator": {
                "did": did,
                "public_key_b64": pub_b64,
                "display_label": display_label,
                "trust_tier": trust_tier,
            },
            "privacy": {
                "exif_stripped": strip_exif,
                "gps_stored": gps_stored,
                "selective_commitments": commitments,
            },
            "bindings": {
                "watermark_id_hex": f"0x{watermark_id:08X}",
                "watermark_id_int": watermark_id,
                "global_phash": phash,
                "global_dhash": dhash,
                "pixel_dims": [image_width, image_height],
            },
        }
        return {
            "unsigned_manifest": unsigned_manifest,
            "priv": priv,
            "pub_b64": pub_b64,
            "did": did,
            "secret_disclosures": secret_disclosures,
            "reference_path": reference_path,
            "features_path": features_path,
            "global_vec": global_vec,
            "phash": phash,
            "dhash": dhash,
            "image_width": image_width,
            "image_height": image_height,
            "watermark_id": watermark_id,
            "ts": ts,
        }

    def finalize_and_store(self, draft: dict[str, Any], hard_pixel_sha256: str) -> dict[str, Any]:
        """Attach hard pixel hash, sign manifest with creator key, append to transparency log."""
        unsigned = draft["unsigned_manifest"]
        unsigned["bindings"]["hard_pixel_sha256"] = hard_pixel_sha256

        payload_bytes = canonical_json(unsigned)
        creator_sig = sign_bytes(draft["priv"], payload_bytes)
        leaf_hash = sha256_bytes(payload_bytes + creator_sig.encode("ascii"))

        with self._conn() as conn:
            last = conn.execute(
                "SELECT log_index, tree_root FROM transparency_log ORDER BY log_index DESC LIMIT 1"
            ).fetchone()
            prev_root = last["tree_root"] if last else "0" * 64
            tree_root = sha256_str(f"{prev_root}|{leaf_hash}")
            log_ts = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
            log_msg = canonical_json(
                {
                    "manifest_id": unsigned["manifest_id"],
                    "leaf_hash": leaf_hash,
                    "prev_root": prev_root,
                    "tree_root": tree_root,
                    "timestamp_utc": log_ts,
                }
            )
            server_sig = sign_bytes(self.server_priv, log_msg)
            cur = conn.execute(
                """
                INSERT INTO transparency_log
                (manifest_id, leaf_hash, prev_root, tree_root, timestamp_utc, server_signature)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (unsigned["manifest_id"], leaf_hash, prev_root, tree_root, log_ts, server_sig),
            )
            log_index = int(cur.lastrowid)

            full_manifest = {
                **unsigned,
                "signature": f"ed25519:{creator_sig}",
                "transparency_log": {
                    "log_index": log_index,
                    "leaf_hash": leaf_hash,
                    "prev_root": prev_root,
                    "tree_root": tree_root,
                    "server_did": self.server_did,
                    "server_signature": f"ed25519:{server_sig}",
                },
            }

            conn.execute(
                """
                INSERT INTO records (
                    manifest_id, watermark_id, action, parent_manifest_id,
                    display_label, trust_tier, creator_did, creator_pub_b64,
                    hard_sha256, phash, dhash, global_vec_json,
                    image_width, image_height, reference_path, features_path,
                    manifest_json, disclosures_json, log_index, revoked, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    unsigned["manifest_id"],
                    draft["watermark_id"],
                    unsigned["action"],
                    unsigned["parent_manifest_id"],
                    unsigned["creator"]["display_label"],
                    unsigned["creator"]["trust_tier"],
                    draft["did"],
                    draft["pub_b64"],
                    hard_pixel_sha256,
                    draft["phash"],
                    draft["dhash"],
                    json.dumps(draft["global_vec"]),
                    draft["image_width"],
                    draft["image_height"],
                    draft["reference_path"],
                    draft["features_path"],
                    json.dumps(full_manifest),
                    json.dumps(draft["secret_disclosures"]),
                    log_index,
                    draft["ts"],
                ),
            )
            conn.commit()
        return {
            "manifest": full_manifest,
            "secret_disclosures": draft["secret_disclosures"],
        }

    def verify_manifest_signature(self, manifest: dict[str, Any]) -> tuple[bool, str]:
        try:
            sig_field = manifest.get("signature", "")
            if not sig_field.startswith("ed25519:"):
                return False, "Missing or unsupported Ed25519 signature prefix"
            sig_b64 = sig_field.split("ed25519:", 1)[1]
            pub_b64 = manifest["creator"]["public_key_b64"]
            unsigned = {
                k: v for k, v in manifest.items() if k not in ("signature", "transparency_log")
            }
            ok = verify_sig(pub_b64, canonical_json(unsigned), sig_b64)
            return (ok, "Valid Ed25519 signature" if ok else "Ed25519 signature mismatch")
        except Exception as exc:
            return False, f"Malformed manifest: {exc}"

    def verify_transparency_entry(self, manifest_id: str, manifest: dict[str, Any]) -> tuple[bool, str]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM transparency_log WHERE manifest_id = ? ORDER BY log_index DESC LIMIT 1",
                (manifest_id,),
            ).fetchone()
        if not row:
            return False, "Manifest not found in transparency log"
        log_data = manifest.get("transparency_log") or {}
        if log_data.get("leaf_hash") and log_data["leaf_hash"] != row["leaf_hash"]:
            return False, "Leaf hash differs from transparency log"
        msg = canonical_json(
            {
                "manifest_id": row["manifest_id"],
                "leaf_hash": row["leaf_hash"],
                "prev_root": row["prev_root"],
                "tree_root": row["tree_root"],
                "timestamp_utc": row["timestamp_utc"],
            }
        )
        if not verify_sig(self.server_pub_b64, msg, row["server_signature"]):
            return False, "Transparency log server signature invalid"
        return True, f"Verified in append-only log at index #{row['log_index']}"

    def verify_full_log_chain(self) -> dict[str, Any]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM transparency_log ORDER BY log_index ASC").fetchall()
        expected_prev = "0" * 64
        for row in rows:
            if row["prev_root"] != expected_prev:
                return {"valid": False, "count": len(rows), "broken_at": row["log_index"]}
            recomputed = sha256_str(f"{row['prev_root']}|{row['leaf_hash']}")
            if recomputed != row["tree_root"]:
                return {"valid": False, "count": len(rows), "broken_at": row["log_index"]}
            msg = canonical_json(
                {
                    "manifest_id": row["manifest_id"],
                    "leaf_hash": row["leaf_hash"],
                    "prev_root": row["prev_root"],
                    "tree_root": row["tree_root"],
                    "timestamp_utc": row["timestamp_utc"],
                }
            )
            if not verify_sig(self.server_pub_b64, msg, row["server_signature"]):
                return {"valid": False, "count": len(rows), "broken_at": row["log_index"]}
            expected_prev = row["tree_root"]
        return {
            "valid": True,
            "count": len(rows),
            "head_root": expected_prev,
            "server_did": self.server_did,
        }

    def get_record(self, manifest_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM records WHERE manifest_id = ?", (manifest_id,)
            ).fetchone()
        return self._row_to_dict(row) if row else None

    def get_by_watermark_id(self, watermark_id: int) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM records WHERE watermark_id = ?", (watermark_id,)
            ).fetchone()
        return self._row_to_dict(row) if row else None

    def list_records(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM records ORDER BY log_index DESC").fetchall()
        return [self._row_to_dict(r) for r in rows]

    def revoke_record(self, manifest_id: str, reason: str = "Key reported compromised") -> bool:
        with self._conn() as conn:
            cur = conn.execute(
                "UPDATE records SET revoked = 1, revoked_reason = ? WHERE manifest_id = ?",
                (reason, manifest_id),
            )
            conn.commit()
            return cur.rowcount > 0

    def _row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["manifest"] = json.loads(d["manifest_json"])
        d["global_vec"] = json.loads(d["global_vec_json"])
        d["disclosures"] = json.loads(d["disclosures_json"])
        d["revoked"] = bool(d["revoked"])
        return d


def generate_watermark_id_int() -> int:
    """32-bit random non-zero ID for the invisible watermark payload."""
    return secrets.randbelow(0xFFFFFFFF - 1) + 1
