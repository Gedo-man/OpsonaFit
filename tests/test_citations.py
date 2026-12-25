from opsonafit.citations import check_answer, content_words, support_rate

PASSAGES = {
    1: "Athletes need 1.2 to 2.0 g of protein per kg of body weight per day.",
    2: "Vitamin K helps blood clot. Leafy greens such as kale and spinach are rich in vitamin K.",
}


def test_sentence_backed_by_its_source_is_supported():
    checks = check_answer("Athletes need 1.2 to 2.0 g of protein per kg each day [1].", PASSAGES)
    assert len(checks) == 1 and checks[0].supported


def test_claim_missing_from_the_cited_passage_is_flagged():
    answer = "Warfarin users must avoid all grapefruit and double their dose in winter [2]."
    (check,) = check_answer(answer, PASSAGES)
    assert not check.supported
    assert check.cited == (2,)


def test_citation_of_a_missing_source_scores_zero():
    (check,) = check_answer("Protein needs rise for athletes [7].", PASSAGES)
    assert check.support == 0.0


def test_uncited_sentences_are_skipped_and_rate_is_computed():
    answer = "Here is a summary. Leafy greens like kale are rich in vitamin K [2]. Bad claim [1]."
    checks = check_answer(answer, PASSAGES)
    assert [c.cited for c in checks] == [(2,), (1,)]
    assert support_rate(checks) == 0.5
    assert support_rate([]) is None


def test_plural_and_singular_words_match():
    assert content_words("proteins needs") == content_words("protein need")
