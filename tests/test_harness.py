from ctxmem.bench.tasks import grade, mask


def test_mask_hides_internal_symbols_keeps_imports():
    code = "call memcpy\ncall inflate_fast\nmov rax,QWORD PTR [rip+crc_table]\njmp inflate_fast"
    m = mask(code, {"inflate_fast"})
    assert m == "call memcpy\ncall FUNC\nmov rax,QWORD PTR [rip+DATA]\njmp FUNC"


def test_grade():
    task = {"truth": {"project": "zlib", "function": "crc32_z", "changed_in": ["1.2.12", "1.3"]}}
    g = grade(task, {"project": "zlib", "function": "crc32_z", "changed_in": ["v1.2.12", "1.3"], "notes": ""})
    assert g == {"identified": True, "changed_exact": True, "changed_f1": 1.0}
    g = grade(task, {"project": "zlib", "function": "crc32", "changed_in": ["1.2.12"], "notes": ""})
    assert g["identified"] is False and 0 < g["changed_f1"] < 1
    assert grade(task, None)["identified"] is False
