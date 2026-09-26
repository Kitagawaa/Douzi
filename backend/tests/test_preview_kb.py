import pytest

from scripts.preview_kb import main


def test_preview_selected_file_shows_mapped_type_and_full_sections(capsys):
    main(["returns-policy.md"])

    output = capsys.readouterr().out
    assert "returns-policy.md" in output
    assert "content_type=policy" in output
    assert "退货退款政策 / 无理由退货 / 适用范围" in output
    assert "自签收之日起 7 天内" in output
    assert "product-faq.md" not in output


def test_preview_rejects_unknown_file():
    with pytest.raises(SystemExit):
        main(["unknown.md"])
