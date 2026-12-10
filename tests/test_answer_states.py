"""The three answer states must never be signalled by colour alone.

WHY THIS IS A TEST AND NOT A STYLE NOTE
---------------------------------------
cited / thin / refused / unavailable is the product's central honesty claim:
an answer backed by a pack must not look like an answer that was not. If that
distinction is carried only by a border colour, it disappears in greyscale, for
a colour-blind reader, and for a screen reader, which is to say it disappears
for exactly the people least able to compensate.

These are static checks against the source. They are cheap and they target the
specific regression: someone adds a state, or restyles a card, and quietly
removes the text label that was doing the real work.
"""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
# In the product these checks run against ui/chat.js and ui/chat.css. The
# public repo ships the same source-card code as ui/grounding.js/.css.
CHAT_JS = ROOT / "ui" / "grounding.js"
CHAT_CSS = ROOT / "ui" / "grounding.css"

STATES = ("cited", "thin", "refused", "unavailable")


@pytest.fixture(scope="module")
def js():
    return CHAT_JS.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def css():
    return CHAT_CSS.read_text(encoding="utf-8")


def test_every_state_has_a_text_label(js):
    """A badge word, not just a colour. This is the accessibility guarantee."""
    block = re.search(r"const SOURCE_STATE_COPY = \{(.*?)\n  \};", js, re.S)
    assert block, "SOURCE_STATE_COPY not found in %s" % CHAT_JS.name
    body = block.group(1)

    for state in STATES:
        entry = re.search(
            re.escape(state) + r":\s*\{(.*?)\},", body, re.S)
        assert entry, "state %r missing from SOURCE_STATE_COPY" % state
        label = re.search(r"label:\s*'([^']+)'", entry.group(1))
        assert label and label.group(1).strip(), (
            "state %r has no text label. Colour alone is not a signal." % state)
        head = re.search(r"head:\s*'([^']+)'", entry.group(1))
        assert head and head.group(1).strip(), (
            "state %r has no explanatory text" % state)


def test_state_labels_are_distinct(js):
    """Two states sharing a label is the same failure as having none."""
    labels = re.findall(r"label:\s*'([^']+)'", js)
    assert len(labels) == len(set(labels)), "duplicate state labels: %s" % labels


def test_every_state_has_its_own_css_rule(css):
    for state in STATES:
        assert ".srcs-%s" % state in css, (
            "no .srcs-%s rule in %s, so that state renders unstyled" % (state, CHAT_CSS.name))


def test_thin_is_visually_distinct_from_cited(css):
    """A weak match must not read as a confident one at a glance."""
    cited = re.search(r"\.srcs-cited\s*\{([^}]*)\}", css)
    thin = re.search(r"\.srcs-thin\s*\{([^}]*)\}", css)
    assert cited and thin
    assert "--gold" in cited.group(1), "cited should carry the confident accent"
    assert "--warn" in thin.group(1), "thin should carry the caution accent"
    assert cited.group(1).strip() != thin.group(1).strip()


def test_the_warn_token_exists_and_is_not_gold(css):
    """Amber has to be its own token, or thin silently inherits confident gold."""
    warn = re.search(r"--warn:\s*(#[0-9A-Fa-f]{6})", css)
    gold = re.search(r"--gold:\s*(#[0-9A-Fa-f]{6})", css)
    assert warn, "--warn token missing"
    assert gold
    assert warn.group(1).lower() != gold.group(1).lower()


def test_the_card_is_announced_to_assistive_tech(js):
    """Provenance should reach a screen reader, politely, after the answer."""
    assert "setAttribute('role', 'note')" in js
    assert "setAttribute('aria-live', 'polite')" in js


def test_source_paths_are_text_not_links(js):
    """The pack folders sit OUTSIDE the web root, so a link would 404.

    A dead link promising "go read the original yourself" is worse than a path
    the user can find in the drive's file explorer, because it breaks the one
    claim the source card is making.
    """
    block = re.search(r"function renderSources\(.*?\n  \}\n", js, re.S)
    assert block, "renderSources not found"
    body = block.group(0)
    assert "createElement('a')" not in body, (
        "renderSources creates a link. Pack files are not served, so it would 404.")
    assert "srcs-path" in body


def test_summarized_works_are_marked_as_our_prose(js):
    """The user is entitled to know which one they are being handed.

    A primary source is the record. A summary is our own writing about someone
    else's in-copyright book. Presenting them identically would overstate the
    second, and it is also the state a rights review flagged as the largest exposure.
    """
    assert "summarized_works" in js
    assert "our summary, not the original work" in js


def test_the_answer_text_has_its_own_node(js):
    """Streaming writes textContent, which would wipe a card appended beside it.

    The card lives in .msg-body and the streamed answer in .msg-text, so the
    two cannot destroy each other. This bit is easy to undo by accident.
    """
    assert 'class="msg-text"' in js
    assert "querySelector('.msg-text')" in js


def test_stored_turns_rerender_their_sources(js):
    """Sources must survive a reload, and must come from what was stored.

    Re-querying on render would be worse than losing them: the packs or the
    scorer could have changed since, and the card would then describe an answer
    that was never given.
    """
    assert "msg.role === 'assistant' && msg.retrieval" in js
