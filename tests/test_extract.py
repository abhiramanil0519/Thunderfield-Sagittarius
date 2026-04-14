from ctxmem.ingest.extract import normalize_insn


def test_addresses_and_rip_offsets_are_normalized_away():
    a, _, ca = normalize_insn("mov rax,QWORD PTR [rip+0x2ec2]        # 4010 <crc_table>", "f")
    b, _, cb = normalize_insn("mov rax,QWORD PTR [rip+0x1a08]        # 3120 <crc_table>", "f")
    assert a == b == "mov rax,QWORD PTR [rip+crc_table]"
    assert ca == cb == []          # layout offsets are not identifying constants


def test_calls_keep_callee_name_and_intra_function_jumps_collapse():
    insn, callee, _ = normalize_insn("call   1050 <memcpy@plt>", "f")
    assert (insn, callee) == ("call memcpy", "memcpy")
    insn, callee, _ = normalize_insn("jne    11a0 <f+0x67>", "f")
    assert (insn, callee) == ("jne L", None)


def test_real_immediates_are_kept_as_constants():
    insn, _, consts = normalize_insn("mov edx,0xfff1", "adler32")   # 65521, adler's BASE
    assert consts == [65521]
    _, _, consts = normalize_insn("mov QWORD PTR [rbp-0x1a8],rdi", "f")
    assert consts == []            # stack displacement, not a constant
