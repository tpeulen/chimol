"""Every button of the movie transport says what it does, not the command it runs."""
from chimol.ui.gui._common import MOVIE_BUTTONS, MOVIE_TOOLTIPS


def test_every_transport_button_has_a_plain_tooltip():
    for _glyph, command in MOVIE_BUTTONS:
        text = MOVIE_TOOLTIPS.get(command)
        assert text and text != command, command
