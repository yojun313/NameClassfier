# CSED490E Final Presentation — Speaker Script (English)

About 15 minutes at a normal speaking pace (roughly 2,000 words). Times in parentheses are targets per slide.
The same text is stored in the speaker notes of `CSED490E_NameClassifier_Final.pptx`.

## Slide 1 — Title (0:20)

Hello, we are presenting our project on Korean name-pattern classification. The talk has three parts: how we built the dataset and a shared test set, the three models we trained on it, and what the comparison tells us.

## Slide 2 — Motivation (0:45)

The starting point is PCSS, a POSTECH service for finding computer science researchers. To find Korean researchers, it takes author names from DBLP, sends each name to the Grok API, and a researcher reviews the candidates that come back.

We wanted to replace that API call with a local model that looks only at the name string. Recall matters most here. If the model misses a name, nobody ever reviews it, but a false alarm is simply removed by the reviewer. I should say that we did not measure the cost of the current workflow, so this is our motivation, not a result.

## Slide 3 — Task (0:40)

The input is one romanized name and the output is a naming pattern. Kim Minsoo and Min-soo Kim follow the Korean pattern. Wei Zhang and Susan Gilbert do not.

Two things to keep in mind. The label describes how the name is spelled; it is not a verified nationality. And the model sees nothing but the name. The difficult case is the last row, David Kim: a Western given name with a Korean surname. Whether that should count depends on who is using the system.

## Slide 4 — Three classes, two policies (0:45)

So we did not force that decision into the labels. We use three classes: not Korean, Korean, and a third class for a Western given name followed by a Korean surname.

The model outputs three probabilities, and the binary decision is made afterwards. If you want to include overseas-style names, the score is P(1) plus P(2). If you want to exclude them, the score is P(1). Both use a threshold of 0.5, so one model serves both policies. This is a change from our proposal, where the target was a continuous score, and the set of methods also changed.

## Slide 5 — Data (0:50)

The dataset has 4.79 million names from five sources. The core is real people: Wikidata, labeled by nationality, and official athlete lists. On top of that we added synthetic personas from NVIDIA for many countries, and synthetic Korean names.

Real Korean names were scarce, only about 23 thousand, so each synthetic Korean name was written in several romanizations. The surname can be Gang or Kang, the given name can be joined, hyphenated or split, and either part can come first. That gives about twelve spellings per name. In the end only 7.8 percent of the rows are real people, and none of the labels came from an LLM.

## Slide 6 — Splits and labels (0:50)

With twelve spellings of the same name, a random split would leak. So we link all spellings of a name into one group and put the whole group into a single split. We also removed any group that touches our older binary benchmark, and groups whose labels disagreed.

The three-class labels come from rules: the source tells us Korean or foreign, and two dictionaries, Korean surnames and Western given names, decide class 2. The sources had fewer than four thousand class-2 names, so we synthesized about 148 thousand. Two borderline rules are worth mentioning. Jacob Chang is class 0, because Chang is rarely Korean, and Kim Wilson is class 0, because the last token is the surname.

## Slide 7 — Shared test set (0:50)

Three of us were training different models at the same time, so we needed one test set that nobody trains on. We carved thirty thousand names out of the test split, ten thousand per class.

We moved whole name groups, kept at most three spellings of each, and dropped the remaining spellings from the data entirely. About 21 percent are real people, which is higher than in the full dataset. One design choice matters later: the Western given names used in the synthetic class-2 rows never appear in class 2 of the training data. And we checked the overlap with train, validation and the internal test split: zero names, zero groups.

## Slide 8 — Protocol (0:30)

The protocol is the same for every method. Train on the training split, choose every setting on validation, and evaluate once on the shared test set with the settings frozen. The main metric is macro F1 over the three classes. We also report per-class F1, the confusion matrix, and binary precision and recall under both policies.

## Slide 9 — Three methods (0:35)

Our research question is how much pretrained language knowledge a short-string classifier actually needs. So we compare three models that read a name in different ways. Qwen with LoRA uses a pretrained language model. The character n-gram language model is generative and learns only from character counts. The linear SVM uses character n-gram features and a few hand-designed scores. The last two use no pretraining and train on a CPU.

## Slide 10 — Qwen + LoRA: method (0:40)

The first method. The name is tokenized and passed through Qwen3 0.6B. The base weights stay frozen; we train only LoRA adapters of rank 16 and a linear head on the last token's hidden state, which outputs the three class probabilities.

Training used 3.9 million names for three epochs and took a little over four hours on two GPUs. We selected the checkpoint by validation macro F1, which peaked at epoch 2.

## Slide 11 — Qwen + LoRA: results (0:50)

On the shared test set, macro F1 is 0.9959. That is 122 errors in thirty thousand names. Classes 0 and 1 are almost never wrong; 96 of the errors are in class 2, in the bottom row of the matrix.

And those errors are not spread evenly. Of the 79 errors on synthetic class-2 names, 68 come from just four given names. Mirta and Mirna look like the Korean names Mira and Mina, so "Mirna Kang" is read as a Korean name. Hope and Yessenia go the other way and are read as non-Korean.

## Slide 12 — Character LM: method (0:50)

The second method asks a simple question: which language model explains this name best? First, we train one character 7-gram model per class and compare the likelihoods. That alone has a weakness. In "Isaac Jang", most of the characters belong to the Western part, so the whole-name score is pulled toward non-Korean.

So in the second step each word is scored separately, Korean-word model against foreign-word model. In the table, Isaac gets minus twenty and Jang gets plus six: one foreign word and one Korean word, which is exactly class 2. A small logistic regression fitted on validation turns these features into three probabilities.

## Slide 13 — Character LM: results (0:45)

Macro F1 is 0.9896. The per-word scores are what make it work: without them, class-2 F1 is 0.967, and with them it is 0.986.

The typical error is in the bottom-left of the matrix: 212 class-2 names called non-Korean, such as Vladimir Park, where the Western word dominates. A smaller group goes the other way: "Ron Son" is read as Korean because Ron looks like a Korean syllable. The cost is very low. Training takes 16 seconds on a CPU, and ten thousand names are scored in about 0.3 seconds.

## Slide 14 — Linear SVM: method (0:50)

The third method is a linear SVM. The baseline uses character n-gram TF-IDF with surname-candidate and role features, about 330 thousand dimensions.

To this we added just six scores. Each one comes from a small character model of one group of names: Korean given names, Chinese-sphere names, or the Western given names seen in class 2. Two scores ask whether the non-surname part looks more Korean or more Chinese. Four scores describe how Western, Korean or Chinese each given-name token looks. No external name dictionary is used. Because these scores depend on labels, they are cross-fitted in three folds by name group, so a training row is never scored by a profile built from itself.

## Slide 15 — Linear SVM: results (0:45)

Macro F1 is 0.9955. The chart shows what the six scores do: the baseline makes 273 errors, and the selected model makes 135. Some names are fixed completely: Jeff goes from 45 errors to zero, and Mirna from 22 to zero. Others, like Autumn and Pilar, remain.

One caveat, stated in the report itself. These scores were designed after looking at errors on the shared test set, so for this model the test set is not fully blind. The choice among the variants was made on validation only.

## Slide 16 — Comparison (1:00)

Here are all three on the same thirty thousand names. Qwen has the highest macro F1 at 0.9959, the SVM is at 0.9955, and the character language model at 0.9896.

The gap between Qwen and the SVM is 13 names, so we do not claim that one is better. If you care about recall under the include policy, the SVM actually misses the fewest names, 26, against 57 for Qwen. The SVM's binary figures are derived from its confusion matrix, since it does not output probabilities.

The chart shows that for every method most errors are class 2, the red part. But the direction differs. The character model calls them non-Korean, the SVM calls them Korean, and Qwen is split evenly.

## Slide 17 — Accuracy versus cost (0:45)

Now cost. The horizontal axis is training time on a log scale. The character model trains in 16 seconds, the SVM in about ten minutes, and Qwen in four hours on two GPUs.

So on this test set, a linear model with no pretraining, trained on a CPU, is within 0.04 points of the fine-tuned language model. The character model gives up 0.6 points and trains in seconds. This is training time only. The SVM needed feature design by a person, and we measured inference speed only for the character model.

## Slide 18 — Where they fail (0:55)

The errors have a common shape. In all three methods about 80 percent of the errors are class 2. But the names differ: Qwen fails on Mirna and Mirta, the SVM on Autumn, the character model on Vladimir and Ron.

We see three causes. First, unseen Western given names, especially ones that look like Korean syllables or are not English. Second, short surnames shared across cultures: Thomas Ye is class 0 and Vladimir Park is class 2, and only the surname separates them. Third, label errors. Cuc Lim and Kalpeshkumar Baik are labeled class 2, all three models say class 0, and the models are right. Since each method fails on different names, combining them is a natural next step.

## Slide 19 — Real people (0:40)

Most of the test set is synthetic, so here are the real people only. On the 1,205 real Korean names, accuracy is between 0.992 and 0.995 for all three methods, and Qwen makes the fewest errors on real people overall.

Two gaps remain. Only 11 real people are in class 2, so we cannot say how well real overseas-Korean names are handled. And on our older binary benchmark of real people, only the character model has been run; it reaches F1 0.968, with most false positives on Chinese names.

## Slide 20 — PCSS run (0:45)

Finally, we ran the Qwen model on the real PCSS list: 4.1 million DBLP author names. About 3% come out Korean and 0.27% as class 2. The whole list took about 31 minutes; a single RTX A4000 classifies more than 3,000 names per second, and a 48-core CPU about 270.

For 616 thousand of these names we have the current Grok score, and the two agree on 99.3%. Of the 2,595 names the model newly counts as Korean, 856 are class 2, such as Rachel Lee, which Grok scored around 0.3 or 0.4. That is the policy difference, not an error. Some new class-1 calls are Chinese names, our known weak spot, and among the dropped names there are both corrections, like Kim Bruce, and misses. Nobody has reviewed these disagreements yet.

## Slide 21 — Limitations (0:40)

The limitations follow from that. The test set is mostly synthetic and labeled by the same rules as the training data, so these numbers are not performance in use. The classes are balanced, while DBLP is mostly non-Korean, so precision will be lower. We have no human-labeled reference. Class 2 covers only the given-name-first order. And on real DBLP names we have only measured agreement with Grok; nobody has checked the disagreements by hand.

## Slide 22 — Conclusions (0:50)

To conclude. We built a three-class dataset of 4.79 million names and a shared test set with no overlap with the training data, and compared three methods under one protocol.

All three reach a macro F1 of about 0.99. The pretrained model and the feature-engineered linear model are indistinguishable here, and a character language model comes within 0.6 points after 16 seconds of training. For this task, reading the name word by word mattered more than pretraining: that single idea lifted class-2 F1 in both lightweight models. The errors that remain come from the task itself.

## Slide 23 — Closing (0:10)

That is all from us. Thank you for listening. We are happy to take questions.
