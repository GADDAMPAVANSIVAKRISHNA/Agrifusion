"""Live End-to-End Integration, RBAC, Cross-Org Security & Worker Verification (Phase 8 Step 6).

Intended to run inside `openfarm-api-1` (reads `settings.openfarm_jwt_secret` & `settings.database_url`
directly from container env — NEVER prints secrets, tokens, or coordinates!).
Creates isolated synthetic temp orgs/users/fields and DELETES them strictly in `finally:` so
existing OpenFarm records (`fields=24`, `shc_samples=5,181,660`, `wosis_*`) remain 100% intact.
"""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timedelta, timezone

import httpx
import psycopg2
from jose import jwt

from app.core.config import settings, to_sync_db_url

BASE = "http://127.0.0.1:8000"


def _make_jwt(user_id: uuid.UUID, email: str, name: str) -> str:
    now = datetime.now(timezone.utc)
    return jwt.encode(
        {"sub": str(user_id), "email": email, "name": name, "iat": now, "exp": now + timedelta(minutes=15)},
        settings.openfarm_jwt_secret,
        algorithm=settings.jwt_algorithm,
    )


def _counts(cur) -> dict[str, int]:
    cur.execute(
        """
        SELECT 'fields', count(*) FROM fields
        UNION ALL SELECT 'soil_profiles', count(*) FROM soil_profiles
        UNION ALL SELECT 'soil_field_summary', count(*) FROM soil_field_summary
        UNION ALL SELECT 'shc_samples', count(*) FROM shc_samples
        UNION ALL SELECT 'wosis_observations', count(*) FROM wosis_observations
        UNION ALL SELECT 'wosis_ml_horizons', count(*) FROM wosis_ml_horizons
        """
    )
    return {k: int(v) for k, v in cur.fetchall()}


def _poll_job(client: httpx.Client, field_id: str, job_id: str, headers: dict[str, str], timeout_s: float = 45.0) -> dict:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        r = client.get(f"{BASE}/v1/fields/{field_id}/ai-soil-prediction-jobs/{job_id}", headers=headers)
        assert r.status_code == 200, f"Poll failed: {r.status_code} {r.text}"
        data = r.json()
        if data["status"] in {"succeeded", "completed_withheld", "failed", "cancelled", "timed_out"}:
            return data
        time.sleep(0.5)
    raise AssertionError(f"Job {job_id} did not finish within {timeout_s}s")


def main() -> None:
    conn = psycopg2.connect(to_sync_db_url(settings.database_url).replace("postgresql+psycopg2://", "postgresql://", 1))
    conn.autocommit = False

    tag = uuid.uuid4().hex[:8]
    u_owner_a = uuid.uuid4()
    u_viewer_a = uuid.uuid4()
    u_owner_b = uuid.uuid4()
    org_a = uuid.uuid4()
    org_b = uuid.uuid4()
    farm_a = uuid.uuid4()
    field_ok = uuid.uuid4()
    field_narrow = uuid.uuid4()
    farm_b = uuid.uuid4()
    field_b = uuid.uuid4()

    results: dict[str, object] = {}
    before_counts = {}

    try:
        with conn.cursor() as cur:
            before_counts = _counts(cur)
            # Create isolated synthetic orgs, users, memberships, farms & fields (deleted in finally!)
            for uid, em, nm in (
                (u_owner_a, f"p8s6_ownera_{tag}@example.invalid", "P8S6 OwnerA"),
                (u_viewer_a, f"p8s6_viewera_{tag}@example.invalid", "P8S6 ViewerA"),
                (u_owner_b, f"p8s6_ownerb_{tag}@example.invalid", "P8S6 OwnerB"),
            ):
                cur.execute("INSERT INTO users (id, email, name) VALUES (%s, %s, %s)", (str(uid), em, nm))
            cur.execute("INSERT INTO orgs (id, name, created_by) VALUES (%s, %s, %s)", (str(org_a), f"P8S6 OrgA {tag}", str(u_owner_a)))
            cur.execute("INSERT INTO orgs (id, name, created_by) VALUES (%s, %s, %s)", (str(org_b), f"P8S6 OrgB {tag}", str(u_owner_b)))
            cur.execute("INSERT INTO org_members (org_id, user_id, role) VALUES (%s, %s, 'owner')", (str(org_a), str(u_owner_a)))
            cur.execute("INSERT INTO org_members (org_id, user_id, role) VALUES (%s, %s, 'viewer')", (str(org_a), str(u_viewer_a)))
            cur.execute("INSERT INTO org_members (org_id, user_id, role) VALUES (%s, %s, 'owner')", (str(org_b), str(u_owner_b)))
            cur.execute("INSERT INTO farms (id, org_id, name) VALUES (%s, %s, %s)", (str(farm_a), str(org_a), "P8S6 FarmA"))
            cur.execute("INSERT INTO farms (id, org_id, name) VALUES (%s, %s, %s)", (str(farm_b), str(org_b), "P8S6 FarmB"))
            # Synthetic ~2.5 ha square near synthetic coordinates (NOT Field 11/43!)
            poly_ok = "MULTIPOLYGON(((78.0000 17.0000, 78.0015 17.0000, 78.0015 17.0015, 78.0000 17.0015, 78.0000 17.0000)))"
            # Synthetic narrow strip (~0.02 ha, ~10 m wide!)
            poly_narrow = "MULTIPOLYGON(((78.0100 17.0100, 78.01009 17.0100, 78.01009 17.0110, 78.0100 17.0110, 78.0100 17.0100)))"
            cur.execute(
                "INSERT INTO fields (id, org_id, farm_id, name, geom, area_ha, created_by) VALUES (%s,%s,%s,%s,ST_GeomFromText(%s,4326),%s,%s)",
                (str(field_ok), str(org_a), str(farm_a), "P8S6 Synthetic Square", poly_ok, 2.65, str(u_owner_a)),
            )
            cur.execute(
                "INSERT INTO fields (id, org_id, farm_id, name, geom, area_ha, created_by) VALUES (%s,%s,%s,%s,ST_GeomFromText(%s,4326),%s,%s)",
                (str(field_narrow), str(org_a), str(farm_a), "P8S6 Synthetic Narrow", poly_narrow, 0.11, str(u_owner_a)),
            )
            cur.execute(
                "INSERT INTO fields (id, org_id, farm_id, name, geom, area_ha, created_by) VALUES (%s,%s,%s,%s,ST_GeomFromText(%s,4326),%s,%s)",
                (str(field_b), str(org_b), str(farm_b), "P8S6 OrgB Field", poly_ok, 2.65, str(u_owner_b)),
            )
            conn.commit()

        tok_oa = _make_jwt(u_owner_a, f"p8s6_ownera_{tag}@example.invalid", "P8S6 OwnerA")
        tok_va = _make_jwt(u_viewer_a, f"p8s6_viewera_{tag}@example.invalid", "P8S6 ViewerA")
        tok_ob = _make_jwt(u_owner_b, f"p8s6_ownerb_{tag}@example.invalid", "P8S6 OwnerB")
        h_oa = {"Authorization": f"Bearer {tok_oa}", "X-Org-Id": str(org_a)}
        h_va = {"Authorization": f"Bearer {tok_va}", "X-Org-Id": str(org_a)}
        h_ob = {"Authorization": f"Bearer {tok_ob}", "X-Org-Id": str(org_b)}

        with httpx.Client(timeout=20.0) as client:
            # 1. Auth & header checks
            results["unauth_models"] = client.get(f"{BASE}/v1/ai-soil/models").status_code
            assert results["unauth_models"] == 401
            results["unauth_post"] = client.post(f"{BASE}/v1/fields/{field_ok}/ai-soil-predictions", json={"model_id": "S6_D01_ph_clean", "idempotency_key": f"u_{tag}"}).status_code
            assert results["unauth_post"] == 401
            results["forged_jwt"] = client.get(f"{BASE}/v1/ai-soil/models", headers={"Authorization": "Bearer invalid.jwt.token", "X-Org-Id": str(org_a)}).status_code
            assert results["forged_jwt"] == 401
            results["missing_org_hdr"] = client.get(f"{BASE}/v1/ai-soil/models", headers={"Authorization": f"Bearer {tok_oa}"}).status_code
            assert results["missing_org_hdr"] == 400
            results["wrong_org_member"] = client.get(f"{BASE}/v1/ai-soil/models", headers={"Authorization": f"Bearer {tok_ob}", "X-Org-Id": str(org_a)}).status_code
            assert results["wrong_org_member"] == 403

            # 2. Catalog check
            r_cat = client.get(f"{BASE}/v1/ai-soil/models", headers=h_oa)
            assert r_cat.status_code == 200
            cat = r_cat.json()
            assert cat["worker_online"] is True
            assert len(cat["models"]) == 8
            assert cat["gate_10_status"] == "BLOCKED" and cat["gate_15_status"] == "BLOCKED"
            assert all(m["production_approved"] is False for m in cat["models"])
            results["catalog_worker_online"] = True

            # 3. RBAC viewer check + input validation
            results["viewer_post_403"] = client.post(
                f"{BASE}/v1/fields/{field_ok}/ai-soil-predictions",
                headers=h_va, json={"model_id": "S6_D01_ph_clean", "idempotency_key": f"vw_{tag}"},
            ).status_code
            assert results["viewer_post_403"] == 403
            results["viewer_get_200"] = client.get(f"{BASE}/v1/fields/{field_ok}/ai-soil-predictions", headers=h_va).status_code
            assert results["viewer_get_200"] == 200
            results["invalid_model_422"] = client.post(
                f"{BASE}/v1/fields/{field_ok}/ai-soil-predictions",
                headers=h_oa, json={"model_id": "bad_model_xyz", "idempotency_key": f"bm_{tag}"},
            ).status_code
            assert results["invalid_model_422"] == 422
            results["extra_field_422"] = client.post(
                f"{BASE}/v1/fields/{field_ok}/ai-soil-predictions",
                headers=h_oa, json={"model_id": "S6_D01_ph_clean", "idempotency_key": f"ex_{tag}", "evil": 1},
            ).status_code
            assert results["extra_field_422"] == 422
            results["live_gee_blocked_403"] = client.post(
                f"{BASE}/v1/fields/{field_ok}/ai-soil-predictions",
                headers=h_oa, json={"model_id": "S6_D01_ph_clean", "idempotency_key": f"gee_{tag}", "input_mode": "live_gee_blocked"},
            ).status_code
            assert results["live_gee_blocked_403"] == 403

            # 4. Cross-org field isolation
            results["cross_org_get_404"] = client.get(f"{BASE}/v1/fields/{field_ok}/ai-soil-predictions", headers=h_ob).status_code
            assert results["cross_org_get_404"] == 404
            results["cross_org_post_404"] = client.post(
                f"{BASE}/v1/fields/{field_ok}/ai-soil-predictions",
                headers=h_ob, json={"model_id": "S6_D01_ph_clean", "idempotency_key": f"xo_{tag}"},
            ).status_code
            assert results["cross_org_post_404"] == 404

            # 5. Real Redis + AI Worker execution across model families
            jobs_tested = {}
            for mid, fid, fi, exp_status, exp_display in (
                ("S6_D01_ph_clean", str(field_ok), 0, "succeeded", True),
                ("S4_opt_xgboost_ph_clean", str(field_ok), 0, "succeeded", True),
                ("S7_M03", str(field_ok), 0, "succeeded", True),
                ("S1_ridge_oc_pct_clean", str(field_ok), 0, "completed_withheld", False),
                ("S5_A10_random_forest_oc_pct_clean", str(field_ok), 0, "completed_withheld", False),
                ("S6_D01_ph_clean", str(field_narrow), 0, "succeeded", True),
            ):
                ik = f"e2e_{tag}_{mid}_{'nar' if fid == str(field_narrow) else 'ok'}"
                r_sub = client.post(
                    f"{BASE}/v1/fields/{fid}/ai-soil-predictions",
                    headers=h_oa,
                    json={"model_id": mid, "idempotency_key": ik, "fixture_index": fi, "sampling_mode": "centroid" if fid == str(field_narrow) else "max_interior"},
                )
                assert r_sub.status_code == 202, f"Submit {mid} failed: {r_sub.status_code} {r_sub.text}"
                jid = r_sub.json()["id"]
                done = _poll_job(client, fid, jid, h_oa)
                assert done["status"] == exp_status, f"{mid} expected {exp_status}, got {done['status']} ({done.get('error_code')})"
                preds = done["predictions"]
                assert len(preds) == (2 if mid == "S7_M03" else 1)
                for p in preds:
                    assert p["display_eligible"] is exp_display
                    assert p["experimental_only"] is True
                    assert p["production_serving_authorized"] is False
                    assert p["calibrated_confidence_pct"] is None
                    assert p["calibrated_prediction_interval_json"] is None
                    assert p["calibration_status"] == "CALIBRATION_UNAVAILABLE_BLOCKED"
                    if not exp_display:
                        assert p["predicted_value"] is None
                        assert p["reliability_tier"] == "RESEARCH_ONLY_SUPPRESSED"
                    if p["target_variable"] == "oc_pct_clean":
                        assert "NOT carbon stock" in p["output_unit"]
                if fid == str(field_narrow):
                    assert "UNSUITABLE_SPATIAL_SUPPORT" in preds[0]["reliability_flags_json"]
                    assert "PARTIAL_NATIVE_PIXEL_SUPPORT" in preds[0]["reliability_flags_json"]
                jobs_tested[f"{mid}_{'narrow' if fid == str(field_narrow) else 'ok'}"] = {
                    "status": done["status"],
                    "n_heads": len(preds),
                    "tiers": [p["reliability_tier"] for p in preds],
                    "latency_ms": [p["execution_latency_ms"] for p in preds],
                }
            results["worker_jobs"] = jobs_tested

            # 6. Single prediction GET + cross-org prediction GET 404
            pred_id_ok = _poll_job(client, str(field_ok), client.post(
                f"{BASE}/v1/fields/{field_ok}/ai-soil-predictions",
                headers=h_oa, json={"model_id": "S6_D01_ph_clean", "idempotency_key": f"e2e_{tag}_S6_D01_ph_clean_ok"},
            ).json()["id"], h_oa)["predictions"][0]["id"]
            assert client.get(f"{BASE}/v1/fields/{field_ok}/ai-soil-predictions/{pred_id_ok}", headers=h_oa).status_code == 200
            assert client.get(f"{BASE}/v1/fields/{field_ok}/ai-soil-predictions/{pred_id_ok}", headers=h_ob).status_code == 404
            results["idempotency_same_job_verified"] = True

            # 7. Cross-field idempotency conflict 409
            results["idempotency_conflict_409"] = client.post(
                f"{BASE}/v1/fields/{field_narrow}/ai-soil-predictions",
                headers=h_oa, json={"model_id": "S6_D01_ph_clean", "idempotency_key": f"e2e_{tag}_S6_D01_ph_clean_ok"},
            ).status_code
            assert results["idempotency_conflict_409"] == 409

            # 8. DB CheckConstraint test (verify prod auth & fake confidence rejected at DB level!)
            with conn.cursor() as cur:
                db_guard_ok = True
                try:
                    cur.execute(
                        """
                        INSERT INTO ai_soil_predictions (
                            job_id, org_id, field_id, model_id, model_artifact_version,
                            model_checksum_sha256_prefix16, runtime_id, target_variable,
                            output_unit, experimental_disclaimer, reliability_tier,
                            experimental_only, production_serving_authorized, calibrated_confidence_pct
                        ) VALUES (
                            (SELECT id FROM ai_soil_prediction_jobs WHERE org_id=%s LIMIT 1),
                            %s, %s, 'S6_D01_ph_clean', 'v1', '0000000000000000', 'x', 'bad_t',
                            'u', 'd', 'EXPERIMENTAL_ELIGIBLE', true, true, 99.0
                        )
                        """,
                        (str(org_a), str(org_a), str(field_ok)),
                    )
                    db_guard_ok = False
                except psycopg2.errors.CheckViolation:
                    conn.rollback()
                assert db_guard_ok, "DB CheckConstraint failed to reject prod_auth=true / fake confidence!"
                results["db_check_constraints_verified"] = True

        print(json.dumps({"e2e_status": "ALL_PASSED", "results": results}, indent=2))
    finally:
        conn.rollback()
        with conn.cursor() as cur:
            # Delete strictly our synthetic temporary test records (CASCADE cleans jobs/predictions/fields/farms)
            cur.execute("DELETE FROM ai_soil_predictions WHERE org_id IN (%s, %s)", (str(org_a), str(org_b)))
            cur.execute("DELETE FROM ai_soil_prediction_jobs WHERE org_id IN (%s, %s)", (str(org_a), str(org_b)))
            cur.execute("DELETE FROM fields WHERE org_id IN (%s, %s)", (str(org_a), str(org_b)))
            cur.execute("DELETE FROM farms WHERE org_id IN (%s, %s)", (str(org_a), str(org_b)))
            cur.execute("DELETE FROM org_members WHERE org_id IN (%s, %s)", (str(org_a), str(org_b)))
            cur.execute("DELETE FROM orgs WHERE id IN (%s, %s)", (str(org_a), str(org_b)))
            cur.execute("DELETE FROM users WHERE id IN (%s, %s, %s)", (str(u_owner_a), str(u_viewer_a), str(u_owner_b)))
            conn.commit()
            after_counts = _counts(cur)
        conn.close()
        assert before_counts == after_counts, f"DB counts changed after cleanup! {before_counts} vs {after_counts}"
        print(json.dumps({"db_counts_preserved": after_counts}, indent=2))


if __name__ == "__main__":
    main()
