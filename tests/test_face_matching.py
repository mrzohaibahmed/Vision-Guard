"""Multi-angle face embedding storage and cosine-similarity match scoring.

These tests never load YOLO or InsightFace: the matching layer takes plain
512-D vectors, so the scoring logic is exercised with synthetic embeddings and
runs in milliseconds.
"""

from __future__ import annotations

import numpy as np
import pytest

import repositories as repo
from models import Employee
from pipeline import CachedIdentity, EmployeeEmbeddingCache

DIM = 512


def unit_vector(seed: int) -> np.ndarray:
    """A deterministic, L2-normalised pseudo-random embedding."""
    rng = np.random.default_rng(seed)
    vector = rng.normal(size=DIM).astype(np.float32)
    return vector / np.linalg.norm(vector)


def near(vector: np.ndarray, noise: float, seed: int = 0) -> np.ndarray:
    """A perturbed copy of `vector` -- stands in for the same face, new frame."""
    rng = np.random.default_rng(seed)
    perturbed = vector + rng.normal(scale=noise, size=DIM).astype(np.float32)
    return perturbed / np.linalg.norm(perturbed)


class TestEmbeddingSerialization:
    def test_four_angles_round_trip(self):
        emp = Employee(employee_id="EMP-001", name="Test")
        angles = [unit_vector(i) for i in range(4)]
        emp.set_embeddings(angles)

        restored = emp.get_embeddings()
        assert restored.shape == (4, DIM)
        for original, back in zip(angles, restored):
            np.testing.assert_allclose(original, back, rtol=1e-6)

    def test_legacy_single_embedding_becomes_a_one_row_matrix(self):
        """Records enrolled before multi-angle support must keep working."""
        emp = Employee(employee_id="EMP-002", name="Legacy")
        emp.set_embedding(unit_vector(9))
        assert emp.get_embeddings().shape == (1, DIM)
        assert emp.get_embedding() is not None

    def test_absent_embedding_is_an_empty_matrix_not_an_error(self):
        emp = Employee(employee_id="EMP-003", name="Unenrolled")
        assert emp.get_embeddings().shape == (0, DIM)
        assert emp.get_embedding() is None

    def test_corrupt_blob_degrades_to_empty(self):
        """A truncated BLOB must not crash the whole cache refresh."""
        emp = Employee(employee_id="EMP-004", name="Corrupt")
        emp.face_embedding = b"\x00" * (DIM * 4 + 7)  # not a multiple of 512 floats
        assert emp.get_embeddings().shape == (0, DIM)

    def test_wrong_dimension_is_refused_at_write_time(self):
        emp = Employee(employee_id="EMP-005", name="Bad dims")
        with pytest.raises(ValueError):
            emp.set_embeddings([np.zeros(128, dtype=np.float32)])


class TestMatchScoring:
    def _cache_with(self, matrix, records):
        cache = EmployeeEmbeddingCache(refresh_interval_seconds=10_000)
        cache._matrix = np.asarray(matrix, dtype=np.float32)
        cache._records = records
        cache._last_refresh = float("inf")  # never refresh from the DB
        return cache

    def test_identical_embedding_scores_one(self):
        vector = unit_vector(1)
        cache = self._cache_with([vector], [CachedIdentity(1, "EMP-001", "Alice")])
        result = cache.match(vector, threshold=0.55)
        assert result.matched
        assert result.employee_id == 1
        assert result.similarity == pytest.approx(1.0, abs=1e-5)

    def test_unrelated_embedding_does_not_match(self):
        cache = self._cache_with([unit_vector(1)], [CachedIdentity(1, "EMP-001", "Alice")])
        result = cache.match(unit_vector(999), threshold=0.55)
        assert not result.matched
        assert result.similarity < 0.55

    def test_threshold_is_inclusive_at_the_boundary(self):
        vector = unit_vector(2)
        cache = self._cache_with([vector], [CachedIdentity(1, "EMP-001", "Alice")])
        assert cache.match(vector, threshold=1.0).matched, "score == threshold must match"

    def test_raising_the_threshold_rejects_a_borderline_face(self):
        vector = unit_vector(3)
        probe = near(vector, noise=0.03, seed=4)  # same face, mild frame-to-frame drift
        cache = self._cache_with([vector], [CachedIdentity(1, "EMP-001", "Alice")])
        lenient = cache.match(probe, threshold=0.2)
        strict = cache.match(probe, threshold=0.99)
        assert lenient.matched and not strict.matched
        assert lenient.similarity == pytest.approx(strict.similarity)

    def test_multi_angle_identity_matches_on_the_best_angle(self):
        """The point of four angles: a profile probe matches the profile row."""
        front, left, right, lit = (unit_vector(i) for i in (10, 11, 12, 13))
        alice = CachedIdentity(1, "EMP-001", "Alice", "Security")
        cache = self._cache_with([front, left, right, lit], [alice] * 4)

        for enrolled_angle in (front, left, right, lit):
            result = cache.match(near(enrolled_angle, noise=0.05, seed=7), threshold=0.55)
            assert result.matched
            assert result.employee_id == 1
            assert result.employee_name == "Alice"

    def test_the_closest_of_several_employees_wins(self):
        alice_v, bob_v = unit_vector(20), unit_vector(21)
        cache = self._cache_with(
            [alice_v, bob_v],
            [CachedIdentity(1, "EMP-001", "Alice"), CachedIdentity(2, "EMP-002", "Bob")],
        )
        result = cache.match(near(bob_v, noise=0.05, seed=3), threshold=0.55)
        assert result.matched and result.employee_id == 2

    def test_unnormalised_probe_is_normalised_before_scoring(self):
        """ArcFace can return an unnormalised `embedding`; scale must not matter."""
        vector = unit_vector(30)
        cache = self._cache_with([vector], [CachedIdentity(1, "EMP-001", "Alice")])
        scaled = cache.match(vector * 47.0, threshold=0.55)
        assert scaled.matched
        assert scaled.similarity == pytest.approx(1.0, abs=1e-5)

    def test_empty_cache_never_matches(self):
        cache = self._cache_with(np.zeros((0, DIM), dtype=np.float32), [])
        result = cache.match(unit_vector(1), threshold=0.55)
        assert not result.matched
        assert result.similarity == 0.0

    @pytest.mark.parametrize(
        "probe",
        [np.zeros(DIM, dtype=np.float32),
         np.full(DIM, np.nan, dtype=np.float32),
         np.full(DIM, np.inf, dtype=np.float32)],
    )
    def test_degenerate_probes_are_rejected_without_raising(self, probe):
        cache = self._cache_with([unit_vector(1)], [CachedIdentity(1, "EMP-001", "Alice")])
        assert cache.match(probe, threshold=0.55).matched is False

    def test_dimension_mismatch_is_rejected_without_raising(self):
        """A model swap that changes the embedding size must not crash a worker."""
        cache = self._cache_with([unit_vector(1)], [CachedIdentity(1, "EMP-001", "Alice")])
        assert cache.match(np.ones(128, dtype=np.float32), threshold=0.55).matched is False


class TestCacheRefresh:
    def test_refresh_builds_one_row_per_angle(self, db, api_settings):
        emp = Employee(employee_id="EMP-100", name="Multi Angle", is_active=True)
        emp.set_embeddings([unit_vector(i) for i in range(4)])
        repo.insert_employee(db, emp)

        cache = EmployeeEmbeddingCache(refresh_interval_seconds=0)
        cache.refresh(force=True)
        assert cache.size() == 4
        assert cache._matrix.shape == (4, DIM)
        assert {r.employee_id for r in cache._records} == {emp.id}

    def test_inactive_employees_are_excluded(self, db):
        emp = Employee(employee_id="EMP-101", name="Departed", is_active=False)
        emp.set_embeddings([unit_vector(1)])
        repo.insert_employee(db, emp)

        cache = EmployeeEmbeddingCache(refresh_interval_seconds=0)
        cache.refresh(force=True)
        assert cache.size() == 0

    def test_refresh_rows_are_l2_normalised(self, db):
        emp = Employee(employee_id="EMP-102", name="Scaled", is_active=True)
        emp.set_embeddings([unit_vector(i) * 12.0 for i in range(4)])
        repo.insert_employee(db, emp)

        cache = EmployeeEmbeddingCache(refresh_interval_seconds=0)
        cache.refresh(force=True)
        norms = np.linalg.norm(cache._matrix, axis=1)
        np.testing.assert_allclose(norms, np.ones(4), rtol=1e-5)

    def test_failed_refresh_keeps_the_previous_matrix(self, db, monkeypatch):
        """A DB blip must degrade to stale matching, never to no matching."""
        emp = Employee(employee_id="EMP-103", name="Present", is_active=True)
        emp.set_embeddings([unit_vector(1)])
        repo.insert_employee(db, emp)

        cache = EmployeeEmbeddingCache(refresh_interval_seconds=0)
        cache.refresh(force=True)
        assert cache.size() == 1

        def explode(*args, **kwargs):
            raise RuntimeError("database is down")

        monkeypatch.setattr("pipeline.session_scope", explode)
        cache.refresh(force=True)  # must not raise
        assert cache.size() == 1, "previous embeddings should survive a failed refresh"
