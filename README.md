# Do puns light up both meanings of a word in GPT-2?

A pun like "The shortstop got a rabies shot after he was hit by a **bat**" only works if you hold two meanings at once. This project uses sparse autoencoders (SAEs) to look inside GPT-2 small and ask whether both meanings are active at the pun word.

**Short answer: mostly not, as far as this test can tell.** GPT-2 usually shows one meaning or neither, even in puns. Two of the three words gave a weak hint of a pun effect in layers 9 and 10, but it is small enough to be luck, and the third word could not confirm it.

## How it works

An SAE splits GPT-2's internal activations into 24,576 "latents", many of which respond to something specific. I use the pretrained `gpt2-small-res-jb` SAEs, one for each of GPT-2's 12 layers. Every sentence ends in the word being tested, and the latents are read at that word.

For each word and layer:

1. **Find latents for each meaning.** Compare 15 plain sentences per meaning (such as battery "charge" and attack "charge") and keep up to 10 latents that fire mostly on one of them.
2. **Confirm them** on 5 unseen sentences per meaning.
3. **Test puns.** Count how many puns fire the best confirmed latent for *both* meanings.
4. **Compare with non-puns.** Each pun is paired with a sentence on similar topics where the word has only one meaning. If puns were special, they would fire both latents more often.

| Word | Meanings | Pun | Matching non-pun |
|---|---|---|---|
| charge | battery, attack | John has a robot bull and every day it needs to charge | John has a pet bull and an electric truck that needs to charge |
| interest | money, curiosity | My savings account is so boring that it has no interest | I was bored at the bank while they explained my savings account interest |
| bat | animal, sport | The shortstop got a rabies shot after he was hit by a bat | The shortstop got a rabies shot after he was bitten by a bat |

Each word has 10 pairs, with the non-puns split evenly between its two meanings.

## Results

Each cell shows how many **puns / non-puns** (out of 10 each) fire both latents. **Bold** marks layers where the result can be trusted most: each latent fired on at least 4 of the 5 non-puns with its own meaning. A dash means a meaning had no confirmed latent.

| Layer | charge | interest | bat |
|---|---|---|---|
| 0 | - | - | - |
| 1 | 1 / 3 | - | - |
| 2 | 0 / 0 | 4 / 3 | 0 / 0 |
| 3 | 1 / 0 | 3 / 1 | 2 / 0 |
| 4 | 0 / 0 | 0 / 0 | **3 / 7** |
| 5 | **0 / 0** | 0 / 0 | **1 / 5** |
| 6 | 2 / 0 | 1 / 1 | 0 / 0 |
| 7 | 2 / 2 | 1 / 0 | 0 / 1 |
| 8 | **1 / 3** | 0 / 0 | **2 / 2** |
| 9 | **2 / 0** | **5 / 2** | 0 / 0 |
| 10 | **3 / 0** | 1 / 0 | 0 / 0 |
| 11 | 0 / 0 | 2 / 1 | **0 / 0** |

![Results for charge](results/charge_all_layers.png)

![Results for interest](results/interest_all_layers.png)

![Results for bat](results/bat_all_layers.png)

### What I take from this

- **GPT-2 usually shows one meaning or neither.** Only one cell reaches even half of the puns.
- **"Bat" could not test the hint.** At layer 9 its animal latent fired on only 1 of 5 animal non-puns, so 0 / 0 says little. At layer 11, where both latents work, no pun fired both.
- **GPT-2 does separate the meanings in ordinary sentences.** For "charge" at layer 10, each of the 10 non-puns fired the right latent and not the other one.
- **Single latents are unreliable detectors.** Most cells in the table are not bold. This limits the method as much as anything about puns.

## Limits

- **It is small.** Three words, 10 pairs each, one small model and one set of SAEs. Only a large effect would show up.
- **Any firing counts, however weak.** If each latent has to reach 10% of its normal strength, "interest" at layer 9 drops from 5 / 2 to 3 / 2.
- **A missing latent is not a missing meaning.** GPT-2 may represent a meaning in a way that these latents do not capture.
- **Firing both would not show understanding.** It would only show that both meanings are represented, which any ambiguous sentence might do.
