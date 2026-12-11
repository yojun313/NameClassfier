# CSED490E final presentation: likely questions

Short spoken answers, with the slide that backs each one. Numbers are from the shared test set
(30,000 names, 10,000 per class) unless stated otherwise. The Korean version is `CSED490E_Final_QA_KO.md`.
All three models are published in one Hugging Face Hub repository:
`huggingface.co/yojun313/korean-name-pattern-classification` (folders `qwen3_lora/`, `svm/`, `charlm/`).

## Task and labels

**Q1. Why not just look up the surname in a list of Korean surnames?**
Kim, Lee, Park and Choi are shared with Chinese, Vietnamese and English names, so a surname list gives
many false positives (Wei Lee, Thomas Ye). The given name decides most cases. A surname rule also cannot
separate class 1 from class 2. (Slides 3, 18)

**Q2. Isn't this classifying people by ethnicity?**
The label describes how a name is written, not anyone's nationality, and the model sees only the name.
In PCSS the output is a candidate list that a person reviews; nobody is accepted or rejected by the model
alone. That is also why we tune for recall. (Slides 2, 3)

**Q3. Why three classes instead of a binary label or a score?**
Whether David Kim counts as Korean depends on who uses the list. With three classes that decision moves
out of the label and into a threshold: include = P(1) + P(2), exclude = P(1), both at 0.5. One model
serves both policies. (Slide 4)

**Q4. Why is Jacob Chang class 0 and Kim Wilson class 0?**
Chang is a common Chinese surname and rarely a Korean one in romanized form, so the rule does not treat it
as a Korean surname. In Kim Wilson the last word is the surname, and Wilson is not Korean. Class 2 covers
only the Western-given-name-first order. (Slide 6)

**Q5. Who checked the labels?**
No one by hand. Labels come from the source (nationality in Wikidata, team rosters, the synthetic
generator) plus dictionary rules. We found some label errors, for example Cuc Lim and Kalpeshkumar Baik,
which all three models call class 0. A human-labelled test set is the main missing piece. (Slides 18, 21)

## Data and evaluation

**Q6. Most of the data is synthetic. Do the scores mean anything for real names?**
They measure how well a model learns the labelling rules, not real-world accuracy. That is why we report
real people separately: on 1,205 real Korean names all three methods are at 0.998 accuracy or higher,
and we ran all three models on the 4.1 million real PCSS author names. There they make the same decision
as the current API on about 99% of the names that have an API score, which is agreement, not accuracy.
(Slides 19, 20, 21)

**Q7. How did you prevent leakage between train and test?**
All romanizations of one name form a group, and a group goes to exactly one split. For the shared test
set we moved whole groups, kept at most three spellings per group and dropped the rest. We checked:
zero shared names and zero shared groups with train, validation and the internal test. The Western
given names used for synthetic class 2 in the test set never appear in class 2 of the training data.
(Slides 6, 7)

**Q8. Why macro F1?**
Class 2 is small in the real data but is the class we care about most. Macro F1 weights the three classes
equally, so it cannot hide class 2 errors behind easy class 0 names. (Slide 8)

**Q9. The test set is balanced. What precision should we expect on DBLP?**
Lower. Only 3.4% to 3.9% of the PCSS names come out Korean under the include policy, depending on the
model, so even a small false-positive rate on non-Korean names becomes a large share of the candidates. We did not measure precision at that base rate. (Slides 20, 21)

## Methods

**Q10. Why Qwen3-0.6B, and why the base model?**
It is small enough to fine-tune on two GPUs in about four and a half hours, and at inference it needs
less than 7 GiB of GPU memory at a batch size of 2,048. We use it as an encoder
with a classification head, not as a chat model, so the instruction-tuned version brings nothing.
(Slide 10)

**Q11. Why LoRA instead of full fine-tuning?**
LoRA trains only small rank-16 adapters and the head, so training is cheaper and the base weights stay
shared. We did not run full fine-tuning, so we cannot say how much accuracy it would add.
(Slide 10)

**Q12. Why not just prompt a large LLM, like PCSS already does with Grok?**
That is what we want to replace: one API call per name, an external service and an output that is not
reproducible. A local model gives a fixed answer, runs offline and gives class probabilities we can
threshold. (Slide 2)

**Q13. How does the character LM handle a name like Isaac Jang?**
Whole-name models alone let the long Western part dominate. The second stage scores each word with a
Korean-word and a foreign-word model: Isaac −22, Jang +6, which is the shape of class 2. A small logistic
regression fitted on validation turns the features into probabilities. Word scores raise class 2 F1 from
0.961 to 0.986, and macro F1 from 0.9736 to 0.9892. (Slides 12, 13)

**Q14. What are the six SVM style scores?**
Each comes from a small character model built from one group of training names: Korean, Chinese-region,
and Western names seen in class 2. Two compare the non-surname part as Korean vs Chinese; four rate each
word as Western, Korean or Chinese. They use no outside dictionary and are cross-fitted in three folds by
name group, so no training row is scored by a model that saw it. (Slides 14, 15)

**Q15. The SVM scores were designed after looking at test errors. Isn't that test-set tuning?**
Yes, partly, and we say so on the slide. The choice among variants used validation only, but the idea for
the features came from shared-test mistakes, so the SVM number is not fully blind. (Slide 15)

## Results

**Q16. Is Qwen really better than the SVM?**
On this test set, yes, by a modest margin: 169 errors against 220 out of 30,000, macro F1 0.9944 against
0.9927. We did not run a significance test and each number is one training run. The SVM is ahead on
one thing: under the include
policy it misses fewer names (29 vs 99), because its class 2 mistakes mostly land in class 1, which
still counts as Korean. The same habit costs it under the exclude policy, where its precision, 0.9819,
is the lowest of the three. (Slides 15, 16)

**Q17. Then is pre-training worth it?**
It helps, but it is not required. Qwen is the most accurate on the shared test set and on real people,
and it agrees most often with the API on the PCSS names. But the SVM is only 0.17
points behind and the char LM 0.52 points, and both are fitted in about three minutes on a CPU, against
four and a half hours on two GPUs. Reading the name word by word was worth more than that gap: it gave
the char LM 1.6 points of macro F1. (Slides 17, 19, 20, 22)

**Q18. Where do the models fail?**
More than 80% of every method's errors are class 2. Three causes: Western given names that look like
Korean syllables or are not English (Mirna, Paulina, Autumn, Vladimir); short surnames shared by several
cultures (Thomas Ye vs Vladimir Park); and label errors. The methods mostly fail on different names.
For Qwen, 98 of its 128 errors on synthetic class 2 sit on four held-out given names (Mirna, Paulina,
Yessenia, Marcelino) that appear in training only inside non-Korean names. (Slides 11, 18)

**Q19. Why not ensemble the three models?**
Their errors overlap little: 600 names are wrong for at least one model and only 18 for all three, so an
ensemble is the natural next step. We have not built it; the SVM has no probabilities, so it would need
calibration first. (Slide 18)

**Q20. Why is the threshold 0.5? Did you tune it?**
It is the default and we kept it fixed so all methods are compared the same way. For PCSS, where recall
matters more, a lower include threshold is a reasonable deployment choice. (Slide 4)

## PCSS run

**Q21. About 99% agreement with the API. Does that mean the models are 99% accurate?**
No. The API (Grok) scores are not ground truth; the number only says the two mostly agree. On the 616,508
names that have an API score, the same decision is made for 99.33% (Qwen), 99.12% (SVM) and 98.75%
(char LM) under the include policy. The other 3,495,745 names have no API score, and nobody has reviewed
the disagreements. (Slide 20)

**Q22. What are the disagreements with the API?**
For Qwen there are 4,119 of them. 3,092 names are Korean only for the model: 844 of these are class 2,
like Rachel Lee and Theodore Park, which the API scores 0.4, just under its threshold. That is a policy
difference more than an error. 2,237 are class 1, and some of those, such as Chunhong Pan, may be Chinese
names, which is our known weakness. 1,027 names are Korean only for the API: Kim Bruce and Lee Spector,
where the model treats the last word as the surname, and names like Young June Sah that may be Korean
names the model misses. At the extremes the two agree: of the 17,477 names the API scores 1, Qwen calls
17,446 Korean. The examples were picked by hand and none of this was reviewed by a person. (Slide 20)

**Q23. How fast is it?**
On the 4,112,253 PCSS names: Qwen runs at 13,590 names per second on two A100 80GB GPUs used in parallel
(6,795 per GPU), so the whole list takes 303 seconds. The SVM runs at 15,213 names per second on a single
CPU process (270 seconds), and the char LM at 3,387 (1,214 seconds). None of them sends an external
request. (Slides 17, 20)

**Q24. Do the three models agree with each other on real names?**
Mostly. Under the include policy, 133,925 PCSS names are called Korean by all three, 10,908 by two and
26,266 by only one. Pairwise, Qwen and the SVM make the same decision on 99.61% of the 4.1 million names,
Qwen and the char LM on 99.27%, and the SVM and the char LM on 99.32%. The char LM calls the most names
Korean (161,354, against 147,399 for the SVM and 141,104 for Qwen). (Slide 20)

## Scope

**Q25. Does it work on Hangul input or Korean-given-name + Western-surname order?**
No. Input is romanized text only, and class 2 covers only Western given name followed by a Korean
surname; the second point is on the limitations slide. (Slides 3, 21)

**Q26. Who did what, and is it available?**
Yojun Moon built the dataset, the shared test set and the Qwen model. Mose Kim built the character
n-gram LM. Minsu Kim built the linear SVM. All three models are in one Hugging Face Hub repository,
`yojun313/korean-name-pattern-classification`. (Slides 22, 23)
