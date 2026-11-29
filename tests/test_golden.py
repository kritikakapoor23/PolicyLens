from policylens.golden import load_golden


def test_golden_file_is_valid():
    questions = load_golden()
    assert len(questions) >= 10
    # TODO 6: assert that every id is unique
    # TODO 7: assert that every answerable or numeric question has a source_page
