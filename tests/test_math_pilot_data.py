from math_pilot_data import boxed_answer, canonical_groups, grade, pick_questions


def test_boxed_extraction_uses_last_complete_box_with_nested_braces():
    assert boxed_answer(r"old \boxed{1} new \boxed{\frac{2}{3}}") == r"\frac{2}{3}"
    assert boxed_answer(r"old \boxed{1} unfinished \boxed{2") == "1"
    assert boxed_answer(r"old \boxed{1}" + "x" * 550) == "1"
    assert boxed_answer("#### 5") == ""


def test_canonical_grouping_unites_exact_equivalent_answers_but_respects_structure():
    groups = canonical_groups(["0.5", r"\frac{2}{4}", "2/4", "(1,2)", "[1,2]",
                               r"\{1,2\}", r"\{2,1\}", "4.", "4", "1,234", "1234"])
    assert groups[0] == groups[1] == groups[2]
    assert len(set(groups[3:6])) == 3
    assert groups[5] == groups[6]
    assert groups[7] == groups[8]
    assert groups[9] == groups[10]


def test_grade_does_not_merge_trailing_non_numeric_content_or_use_unboxed_intermediate():
    item = {"ground_truth": "5"}
    ok = grade(r"Therefore \boxed{5.00}", item)
    assert ok["normalized_correct"]
    invalid = grade(r"Therefore \boxed{50/10+1}", item)
    assert not invalid["normalized_correct"]
    assert not grade("5", item)["normalized_correct"]


def test_split_has_exact_level_quotas_and_excludes_all_test_text():
    rows = [{"problem": f"{level} {subject} {idx}", "source_row_id": f"{level}:{subject}:{idx}",
             "solution": r"\boxed{1}", "level": level, "subject": subject}
            for level in (3, 4, 5) for subject in ("a", "b") for idx in range(20)]
    test = [{"problem": "5  a  2"}]
    split = pick_questions(rows, test, ("a", "b"), 23)
    assert len(split) == len({row["source_row_id"] for row in split}) == 64
    assert [sum(row["level"] == level for row in split) for level in (3, 4, 5)] == [22, 21, 21]
    assert all(row["problem"] != "5 a 2" for row in split)


def test_remote_sympy_equivalences_and_malicious_shape_rejection():
    import pytest

    pytest.importorskip("sympy")
    values = canonical_groups([r"\sqrt{8}", r"2\sqrt{2}", "x^2-1", "(x-1)(x+1)",
                              r"\sqrt{2}", "1/0", "2**100000", "().__class__"])
    assert values[0] == values[1]
    assert values[2] == values[3]
    assert values[4] != values[0]
    assert all(value.startswith("lexical:") for value in values[5:])

    unsafe_domains = canonical_groups(["x/x", "1", r"(\sqrt{x})^2", "x"])
    assert unsafe_domains[0] != unsafe_domains[1]
    assert unsafe_domains[2] != unsafe_domains[3]


def test_normalized_degree_and_percent_bind_to_question_units():
    from math_pilot_data import normalized_grade

    degree = {'problem': 'Find the degree measure of angle P.', 'ground_truth': r'60^\circ'}
    assert normalized_grade('60', degree)['normalized_correct']
    assert normalized_grade(r'60^{\circ}', degree)['normalized_correct']
    assert not normalized_grade(r'60\%', degree)['normalized_correct']
    response = {'problem': 'Give the percent error, in percent.', 'ground_truth': '44'}
    assert normalized_grade(r'44\%', response)['normalized_correct']
    percent = {'problem': 'By what percent does the area increase?', 'ground_truth': r'125\%'}
    assert normalized_grade('125', percent)['normalized_correct']
    assert not normalized_grade('1.25', percent)['normalized_correct']
    bare = {'problem': 'In a store with a 44% discount, what is the quantity?', 'ground_truth': '44'}
    assert not normalized_grade(r'44\%', bare)['normalized_correct']
    assert not normalized_grade(r'44^\circ', bare)['normalized_correct']


def test_normalization_matrix_and_interval_preserve_shape_and_boundary():
    from math_pilot_data import canonical_answer

    a = canonical_answer(r'\begin{pmatrix} 26/29 \\ 65/29 \end{pmatrix}')
    b = canonical_answer(r'\begin{bmatrix}\frac{26}{29} \\ \frac{65}{29}\end{bmatrix}')
    c = canonical_answer(r'\begin{pmatrix} \frac{26}{29} & \frac{65}{29}\end{pmatrix}')
    d = canonical_answer(r'\begin{pmatrix} \frac{65}{29} \\ \frac{26}{29}\end{pmatrix}')
    assert a == b and a[1] == 'structured'
    assert a != c and a != d
    assert canonical_answer(r'\begin{pmatrix}1&2\\3\end{pmatrix}')[1] == 'lexical_fallback'
    a = canonical_answer(r'(-5,-2] \cup (-1,3]')
    assert a == canonical_answer(r'(-1,3]\cup ( -5.0, -2 ]')
    assert a != canonical_answer(r'[-5,-2]\cup(-1,3]')
    assert a[1] == 'structured'
    assert canonical_answer(r'\dfrac34') == canonical_answer(r'\frac{3}{4}')


def test_detect_embedded_multiple_choice_markers_but_not_lowercase_or_single_points():
    from math_pilot_data import has_embedded_choices

    assert has_embedded_choices(r'Find x. $\textbf{(A)}1\qquad\textbf{(B)}2\qquad\textbf{(C)}3\qquad\textbf{(D)}4\qquad\textbf{(E)}5$')
    assert has_embedded_choices(r'Find x. $\textbf{(A) }1\qquad\textbf{(B) }2\qquad\textbf{(C) }3\qquad\textbf{(D) }4\qquad\textbf{(E) }5$')
    assert has_embedded_choices('A. red\nB. green\nC. blue\nD. white')
    assert not has_embedded_choices('The points (A), (B), (C) are on the line.')
    assert not has_embedded_choices('Determine (a) volume, (b) surface, (c) perimeter, and (d) mass.')


def test_grouping_never_infers_units_from_hidden_gold():
    from math_pilot_data import normalized_grade

    first = normalized_grade('120', {'problem': 'Find the measure.', 'ground_truth': r'120^\circ'})
    second = normalized_grade('120', {'problem': 'Find the measure.', 'ground_truth': '120'})
    assert first['normalized_key'] == second['normalized_key']
    assert not first['normalized_correct']

    angle = r'The polygon angles are given. Find $\angle A$.'
    assert normalized_grade('120', {'problem': angle, 'ground_truth': r'120^\circ'})['normalized_correct']
    radians = r'In this question all angles are in radians. Find $\angle A$.'
    assert not normalized_grade('120', {'problem': radians, 'ground_truth': r'120^\circ'})['normalized_correct']
