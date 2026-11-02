import pytest

import cxrgaze.product
import cxrgaze.terminal

def test_terminal_version_option(
    capsys: pytest.CaptureFixture[str]
) -> None:

    expected = f'{cxrgaze.product.COMMAND} {cxrgaze.product.VERSION}'

    with pytest.raises(SystemExit) as exception: cxrgaze.terminal.main(['--version'])

    assert exception.value.code == 0
    assert capsys.readouterr().out.strip() == expected

def test_terminal_command_missing(
    capsys: pytest.CaptureFixture[str]
) -> None:

    with pytest.raises(SystemExit) as exception: cxrgaze.terminal.main([])

    assert exception.value.code == 2
    assert 'required: <command>' in capsys.readouterr().err
