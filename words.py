"""The words we can test, and where their sentences come from.

To add a word:
1. Add its two lists of sense sentences and its held-out set to sense_sentences.py.
2. Add its puns, non-puns and non-pun senses to puns.py.
3. Add an entry to WORDS below.

Then run any script with --word, such as: python all_layers.py --word interest
"""

from dataclasses import dataclass

import puns
import sense_sentences
from setup_model import command_line_parser

HELD_OUT_PER_SENSE = 5


@dataclass
class Word:
    name: str
    senses: dict  # {sense name: sentences}, exactly two
    held_out: set
    puns: list
    non_puns: list
    non_pun_senses: list

    def check(self):
        """Stop with a clear message if the sentences are not set up correctly."""

        def require(ok, message):
            if not ok:
                raise ValueError(f"{self.name}: {message}")

        require(len(self.senses) == 2, "needs exactly two senses")
        for sense, sentences in self.senses.items():
            held = len(self.held_out & set(sentences))
            require(
                held == HELD_OUT_PER_SENSE,
                f"{held} held-out sentences match the {sense} list, expected {HELD_OUT_PER_SENSE}",
            )
        require(len(self.puns) == len(self.non_puns), "each pun needs a matching non-pun")
        require(len(self.non_puns) == len(self.non_pun_senses), "each non-pun needs a sense")
        require(
            set(self.non_pun_senses) == set(self.senses),
            f"non-pun senses must use both of {list(self.senses)}",
        )
        for text in [*sum(self.senses.values(), []), *self.puns, *self.non_puns]:
            require(text.endswith(f" {self.name}"), f"must end in the word itself: {text!r}")


WORDS = {
    "charge": Word(
        name="charge",
        senses={
            "battery": sense_sentences.CHARGE_BATTERY_SENTENCES,
            "attack": sense_sentences.CHARGE_ATTACK_SENTENCES,
        },
        held_out=sense_sentences.CHARGE_HELD_OUT,
        puns=puns.CHARGE_PUNS,
        non_puns=puns.CHARGE_NON_PUNS,
        non_pun_senses=puns.CHARGE_NON_PUN_SENSES,
    ),
    "interest": Word(
        name="interest",
        senses={
            "money": sense_sentences.INTEREST_MONEY_SENTENCES,
            "curiosity": sense_sentences.INTEREST_CURIOSITY_SENTENCES,
        },
        held_out=sense_sentences.INTEREST_HELD_OUT,
        puns=puns.INTEREST_PUNS,
        non_puns=puns.INTEREST_NON_PUNS,
        non_pun_senses=puns.INTEREST_NON_PUN_SENSES,
    ),
    "bat": Word(
        name="bat",
        senses={
            "animal": sense_sentences.BAT_ANIMAL_SENTENCES,
            "sport": sense_sentences.BAT_SPORT_SENTENCES,
        },
        held_out=sense_sentences.BAT_HELD_OUT,
        puns=puns.BAT_PUNS,
        non_puns=puns.BAT_NON_PUNS,
        non_pun_senses=puns.BAT_NON_PUN_SENSES,
    ),
}


def add_word_option(parser):
    parser.add_argument("--word", choices=WORDS, default="charge", help="word to test")


def get_word(name):
    word = WORDS[name]
    word.check()
    return word


def word_and_layer_from_command_line():
    parser = command_line_parser()
    add_word_option(parser)
    args = parser.parse_args()
    return get_word(args.word), args.layer
