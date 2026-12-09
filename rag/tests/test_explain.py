import numpy as np

from explain import (
    _l2_normalize,
    build_pca_projection,
    heatmap_html,
    keyword_overlap,
    project_query,
    sentence_relevance,
)

# sentence_relevance()
class TestSentenceRelevance:

    def test_returns_one_tuple_per_sentence(self, embed_model):
        text = (
            "CRP extends LRP to individual concepts. "
            "Each concept corresponds to a convolutional filter. "
            "Relevance is propagated layer by layer."
        )
        result = sentence_relevance("What is CRP?", text, embed_model)
        assert len(result) == 3

    def test_scores_are_floats_between_minus_one_and_one(self, embed_model):
        text = (
            "Concept pruning removes irrelevant filters. "
            "A binary mask is applied to the weights."
        )
        result = sentence_relevance("How does pruning work?", text, embed_model)
        for _, score in result:
            assert isinstance(score, float)
            assert -1.0 <= score <= 1.0

    def test_most_relevant_sentence_scores_highest(self, embed_model):
        """
        The sentence that mentions the query topic should score higher than unrelated sentences
        """
        text = (
            "The weather today is sunny and warm. "
            "CRP attributes network decisions to individual convolutional concepts. "
            "Histopathology images show tissue at microscopic resolution."
        )
        result = sentence_relevance("concept relevance propagation attribution", text, embed_model)
        crp_score = next(s for sent, s in result if "CRP" in sent)
        weather_score = next(s for sent, s in result if "weather" in sent)
        assert crp_score > weather_score, (
            f"Expected CRP sentence to score higher than weather sentence, "
            f"got {crp_score:.3f} vs {weather_score:.3f}"
        )

    def test_short_sentences_are_filtered(self, embed_model):
        """Sentences shorter than 15 chars dropped"""
        text = "OK. CRP extends LRP to individual concept encoders in each layer."
        result = sentence_relevance("concept relevance", text, embed_model)
        sentences = [s for s, _ in result]
        assert not any(len(s) < 15 for s in sentences)

    def test_empty_like_input_returns_fallback(self, embed_model):
        """If no valid sentences are found, returns with score 1.0"""
        result = sentence_relevance("query", "Hi.", embed_model)
        assert len(result) == 1
        assert result[0][1] == 1.0

    def test_original_order_preserved(self, embed_model):
        sentences = [
            "First sentence about mitosis detection.",
            "Second sentence about concept attribution.",
            "Third sentence about layer-wise relevance.",
        ]
        text = " ".join(sentences)
        result = sentence_relevance("relevance", text, embed_model)
        returned_sentences = [s for s, _ in result]
        for orig, ret in zip(sentences, returned_sentences):
            assert orig.strip() == ret.strip()

# heatmap_html()

class TestHeatmapHtml:

    def _make_scores(self, pairs):
        return [(text, score) for text, score in pairs]

    def test_returns_string(self):
        scores = self._make_scores([("Hello world.", 0.5), ("CRP is great.", 0.9)])
        result = heatmap_html(scores)
        assert isinstance(result, str)

    def test_contains_all_sentences(self):
        scores = self._make_scores([
            ("First sentence here.", 0.3),
            ("Second sentence about CRP.", 0.8),
            ("Third sentence about LRP.", 0.5),
        ])
        result = heatmap_html(scores)
        assert "First sentence here." in result
        assert "Second sentence about CRP." in result
        assert "Third sentence about LRP." in result

    def test_uses_span_tags(self):
        scores = self._make_scores([("Some text.", 0.5), ("More text.", 0.9)])
        result = heatmap_html(scores)
        assert result.count("<span") == 2
        assert result.count("</span>") == 2

    def test_background_color_present(self):
        scores = self._make_scores([("Text A.", 0.2), ("Text B.", 0.9)])
        result = heatmap_html(scores)
        assert "background:" in result or "background-color:" in result

    def test_single_sentence_does_not_crash(self):
        scores = self._make_scores([("Only one sentence.", 0.7)])
        result = heatmap_html(scores)
        assert "Only one sentence." in result

# keyword_overlap()

class TestKeywordOverlap:

    def test_finds_shared_terms(self):
        query = "How does concept pruning work in neural networks?"
        chunk = "Concept pruning removes filters based on CRP attribution scores."
        result = keyword_overlap(query, chunk)
        assert "concept" in result
        assert "pruning" in result

    def test_stopwords_excluded(self):
        query = "What is the role of heatmaps in XAI?"
        chunk = "The heatmaps show the role of each concept in the decision."
        result = keyword_overlap(query, chunk)
        for stopword in ["what", "the", "of", "in", "is"]:
            assert stopword not in result

    def test_short_words_excluded(self):
        """Words shorter than min_len=4 should be filtered."""
        query = "CRP LRP XAI are all XAI methods"
        chunk = "CRP and LRP are XAI methods used for attribution"
        result = keyword_overlap(query, chunk, min_len=4)
        for word in result:
            assert len(word) >= 4

    def test_case_insensitive(self):
        query = "Concept Relevance Propagation"
        chunk = "concept relevance propagation extends lrp"
        result = keyword_overlap(query, chunk)
        assert "concept" in result
        assert "relevance" in result
        assert "propagation" in result

    def test_no_overlap_returns_empty(self):
        query = "quantum physics thermodynamics"
        chunk = "mitosis detection histopathology neural network"
        result = keyword_overlap(query, chunk)
        assert result == []

    def test_result_is_sorted(self):
        query = "pruning relevance concept attribution"
        chunk = "relevance attribution concept pruning filters"
        result = keyword_overlap(query, chunk)
        assert result == sorted(result)

    def test_german_stopwords_excluded(self):
        query = "Wie funktioniert das Konzept-Pruning?"
        chunk = "Das Konzept-Pruning entfernt irrelevante Filter durch Maskierung."
        result = keyword_overlap(query, chunk)
        for stopword in ["das", "wie", "durch"]:
            assert stopword not in result

    def test_returns_list(self):
        result = keyword_overlap("test query here", "test chunk text here")
        assert isinstance(result, list)

# _l2_normalize()

class TestL2Normalize:

    def test_rows_have_unit_norm(self):
        mat = np.array([[3.0, 4.0], [1.0, 0.0], [0.0, 5.0]], dtype=np.float32)
        out = _l2_normalize(mat)
        assert np.allclose(np.linalg.norm(out, axis=1), 1.0)

    def test_zero_row_does_not_divide_by_zero(self):
        """A zero vector must stay zero, not become NaN/inf."""
        mat = np.array([[0.0, 0.0], [3.0, 4.0]], dtype=np.float32)
        out = _l2_normalize(mat)
        assert np.all(np.isfinite(out))
        assert np.allclose(out[0], 0.0)

    def test_does_not_mutate_input(self):
        mat = np.array([[3.0, 4.0]], dtype=np.float32)
        before = mat.copy()
        _l2_normalize(mat)
        assert np.array_equal(mat, before)

# build_pca_projection()

class TestBuildPcaProjection:

    @staticmethod
    def _random_embeddings(n=50, dim=32, seed=0):
        rng = np.random.default_rng(seed)
        return rng.standard_normal((n, dim)).astype(np.float32)

    def test_coords_are_2d(self):
        embs = self._random_embeddings()
        _, coords = build_pca_projection(embs)
        assert coords.shape == (len(embs), 2)

    def test_is_deterministic(self):
        """PCA (unlike UMAP) is deterministic: identical input -> identical output."""
        embs = self._random_embeddings()
        _, c1 = build_pca_projection(embs)
        _, c2 = build_pca_projection(embs)
        assert np.allclose(c1, c2)

    def test_reducer_transforms_new_points_to_2d(self):
        embs = self._random_embeddings()
        reducer, _ = build_pca_projection(embs)
        new = _l2_normalize(self._random_embeddings(n=3, dim=embs.shape[1], seed=9))
        assert reducer.transform(new).shape == (3, 2)

    def test_single_feature_is_padded_to_2d(self):
        """A degenerate 1-component fit is padded so 2-D plotting still works."""
        embs = np.array([[1.0], [-2.0], [3.0], [-4.0]], dtype=np.float32)
        _, coords = build_pca_projection(embs)
        assert coords.shape == (4, 2)
        assert np.allclose(coords[:, 1], 0.0)

# project_query()

class TestProjectQuery:

    @staticmethod
    def _fitted_reducer(embed_model, n=30, seed=0):
        dim = embed_model.get_sentence_embedding_dimension()
        rng = np.random.default_rng(seed)
        embs = rng.standard_normal((n, dim)).astype(np.float32)
        return build_pca_projection(embs)

    def test_returns_single_2d_coordinate(self, embed_model):
        reducer, _ = self._fitted_reducer(embed_model)
        coord = project_query("How does CRP differ from LRP?", embed_model, reducer)
        assert coord.shape == (2,)
        assert np.all(np.isfinite(coord))

    def test_same_query_projects_identically(self, embed_model):
        """Deterministic end to end: same query + same reducer -> same point."""
        reducer, _ = self._fitted_reducer(embed_model)
        c1 = project_query("concept relevance propagation", embed_model, reducer)
        c2 = project_query("concept relevance propagation", embed_model, reducer)
        assert np.allclose(c1, c2)

    def test_projection_lands_near_the_fitted_cloud(self, embed_model):
        """A projected query falls within a generous margin of the training span."""
        reducer, coords = self._fitted_reducer(embed_model, n=50)
        coord = project_query("some text about neural network concepts", embed_model, reducer)
        span = coords.max(axis=0) - coords.min(axis=0) + 1e-6
        assert np.all(coord >= coords.min(axis=0) - 5 * span)
        assert np.all(coord <= coords.max(axis=0) + 5 * span)
