# **CSED490E Final Presentation — Speaker Script (English)**

## **Slide 1 — Title (0:20)**

Hello, today we're going to present our project on Korean name-pattern classification.

I'll start by explaining how we built our dataset and test set. Then, we'll introduce the three models we trained and compare their performance.

## **Slide 2 — Motivation (0:45)**

Our project started with PCSS, a service at POSTECH for finding computer science researchers. To identify Korean researchers, PCSS takes author names from DBLP and sends them to the Grok API one by one. A researcher then manually reviews the candidates.

We wanted to see if we could replace the Grok API with a local model that uses only the author's name.

In this task, recall is especially important. If the model misses a Korean name, that researcher never gets reviewed. On the other hand, if the model incorrectly flags a name, the reviewer can simply filter it out.

## **Slide 3 — Task (0:40)**

The input to our model is a single romanized name. What we want to classify is the naming pattern.

For example, Kim Minsoo and Min-soo Kim follow a Korean naming pattern, while Wei Zhang and Susan Gilbert do not.

One important point here is that we're classifying names, not determining people's actual nationality. The model has no information other than the name itself.

Now, look at the last example, David Kim. It has a Western given name and a Korean surname. Whether we should include this type of name depends on how the model will be used.

## **Slide 4 — Three classes, two policies (0:45)**

Instead of treating David Kim as either Korean or non-Korean, we decided to use three classes.

Class 0 is non-Korean, class 1 is Korean, and class 2 is a Western given name followed by a Korean surname.

The model outputs a probability for each class, and we make the binary decision afterwards.

If we want to include overseas-style names, we add the probabilities of classes 1 and 2. If we want to exclude them, we only use the probability of class 1. In both cases, the threshold is 0.5.

This is slightly different from our original proposal, where we planned to predict a continuous score. The methods we ended up using also changed.

## **Slide 5 — Data (0:50)**

Our dataset has about 5.28 million names.

For real names, we used Wikidata with nationality information and official athlete lists. We also added synthetic personas from NVIDIA covering various countries, along with synthetic Korean names.

One problem was that we only had about 23,000 real Korean names. To address this, we generated multiple romanized versions of each synthetic Korean name.

For example, Gang can also be written as Kang. Given names can be written together, with a hyphen, or with a space. We also changed the order of the surname and given name.

This gave us around twelve variations per name. The dataset also has about 480,000 Korean names in other spellings: older romanizations, rare surname spellings such as Choy, Bahk, or Namgung, given names written as separate syllables, and names with initials like S. W. Park.

In the final dataset, 7.1 percent of the rows are real people's names. We did not use an LLM to generate the labels.

## **Slide 6 — Splits and labels (0:50)**

Since we have multiple versions of the same name, we can't simply split the dataset at random. Otherwise, different spellings of the same name could end up in both the training and test sets.

We grouped these variations together and assigned each group to a single split. We also removed groups that overlapped with our separate binary benchmark, as well as groups with conflicting labels.

For labeling, we used nationality information from each source, along with two dictionaries of Korean surnames and Western given names to identify class 2.

We had fewer than 4,000 class-2 names from the original sources, so we generated around 159,000 additional names.

There are also some ambiguous cases. Jacob Chang is labeled class 0 because Chang is rarely Korean. Kim Wilson is also class 0 because our rule treats the last word as the surname.

## **Slide 7 — Shared test set (0:50)**

Since the three of us were developing different models independently, we needed a common test set for a fair comparison.

We selected 30,000 names from the test split, with 10,000 names for each class.

We selected names by group, kept a maximum of three spelling variations per group, and removed the remaining variations from the dataset entirely. Around 21 percent of this test set consists of real people's names.

Finally, we checked for overlap with the training, validation, and internal test sets. There were no overlapping names or name groups.

## **Slide 8 — Protocol (0:30) — Yojun**

We followed the same evaluation procedure for all three models.

Each model was trained on the training set, and all settings were selected using the validation set. Once those settings were fixed, we evaluated the models on the shared test set.

Our main metric is macro F1 across the three classes. We also look at F1 for each class, the confusion matrix, and binary precision and recall under the two policies.

## **Slide 9 — Three methods (0:35)**

The main question we wanted to answer was how much pretrained language knowledge we actually need to classify something as short as a name.

We tested three different approaches.

The first is Qwen with LoRA fine-tuning, which uses a pretrained language model. The second is a character n-gram language model that learns from character counts. The third is a linear SVM using character n-gram features and a few additional scores that we designed.

Unlike Qwen, the other two models do not use pretraining and can be trained on a CPU.

## **Slide 10 — Qwen + LoRA: Method (0:40)**

Let's start with Qwen.

We tokenize the input name and pass it through Qwen3 0.6B. During training, we keep the original model weights frozen and train LoRA adapters with a rank of 16.

We also add a linear classification head that takes the hidden state of the last token and outputs the probabilities for the three classes.

We trained the model on 4.3 million names for three epochs. Training took about four and a half hours using two A100 GPUs.

The validation macro F1 kept improving at every epoch, so the checkpoint we released is the last one, epoch 3.

## **Slide 11 — Qwen + LoRA: Results (0:50)**

On the shared test set, Qwen achieved a macro F1 of 0.9944, with 169 errors out of 30,000 names.

As you can see from the confusion matrix, the model performs very well on classes 0 and 1. However, 146 of the 169 errors come from class 2.

When we looked more closely at the synthetic class-2 samples, we found that 98 out of 128 errors came from just four given names.

For example, Mirna is similar to the Korean given names Mira and Mina. The model classifies a name like Mirna Kang as Korean.

For Paulina, Yessenia, and Marcelino, the opposite happens. Names like Paulina Kim are classified as non-Korean. In our training data, these given names only appear inside non-Korean names.

## **Slide 12 — Character LM: Method (0:50)**

The second approach is based on character-level language models.

We first train a separate character 7-gram language model for each class. We then compare how likely the input name is under each model.

However, there's a problem with looking at the entire name at once. Take Isaac Jang, for example. Since Isaac makes up most of the characters in the name, the overall score tends to favor the non-Korean class.

To address this, we also score each word separately using a Korean-word model and a foreign-word model.

In the first row of the table, Isaac has a score of about minus 22, while Jang has a score of plus 6. This tells us that one word looks foreign and the other looks Korean, which matches our definition of class 2. The other two rows are names the model gets wrong, and I'll come back to them on the next slide.

We then use logistic regression, fitted on the validation set, to convert these features into three class probabilities.

## **Slide 13 — Character LM: Results (0:45)**

The character language model achieved a macro F1 of 0.9892.

We can see the effect of scoring each word separately by looking at the class-2 results. Without the word-level scores, the F1 is 0.961. After adding them, it increases to 0.986.

Most of the errors are in the bottom-left cell of the confusion matrix. There are 189 class-2 names classified as non-Korean. Vladimir Park is one example: the word Vladimir scores minus 42, so the Western given name has too much influence.

We also see cases like Ron Son, which is classified as Korean because Ron resembles a Korean syllable.

In terms of computational cost, fitting the model on 4.3 million names takes under three minutes on a CPU, and inference runs at about 3,400 names per second on a single CPU process.

## **Slide 14 — Linear SVM: Method (0:50)**

Our third model is a linear SVM.

The baseline uses character n-gram TF-IDF, along with surname-candidate and role features. This gives us around 330,000 feature dimensions.

We then added six more scores using small character models trained on different groups of names: Korean given names, Chinese-sphere names, and Western given names from class 2.

Two of these scores measure whether the part of the name that is not the surname looks more Korean or Chinese. The other four capture how Western, Korean, or Chinese each given-name token looks.

We didn't use any external name dictionaries for these features.

Since the scores are based on class labels, we used three-fold cross-fitting by name group. This prevents a training sample from being scored using a character profile that was built from that sample itself.

## **Slide 15 — Linear SVM: Results (0:45)**

The linear SVM achieved a macro F1 of 0.9927, with 220 errors.

Of those, 184 are in class 2, and 160 of them are read as Korean. Almost all of them come from the eight given names in the table. For example, the model reads most names containing Autumn, Pilar, or Dillon as Korean.

None of these given names appears in class 2 of the training data. And because the SVM reads them as Korean rather than non-Korean, these names are still candidates under the include policy.

One caveat is that we designed these scores after looking at errors on the shared test set, so the test set is not fully blind for this model.

## **Slide 16 — Comparison (1:00) — Minsu**

This table summarizes the performance of all three models on the same 30,000 names.

Qwen achieved the highest macro F1 at 0.9944, followed by the SVM at 0.9927 and the character language model at 0.9892.

In terms of errors, that is 169 for Qwen, 220 for the SVM, and 323 for the character model. We did not run a significance test.

If we look at recall under the policy that includes class 2, the SVM actually performs better. It misses 29 names, while Qwen misses 99. Since the SVM does not output probabilities, we calculated its binary metrics from the predicted class.

Looking at the chart below, most of the errors come from class 2 for all three models.

What's interesting is that they make different kinds of mistakes. The SVM tends to classify these names as Korean, which is why it misses so few names under the include policy. The character model and Qwen more often classify them as non-Korean.

## **Slide 17 — Accuracy versus cost (0:50)**

Now let's compare the costs.

In the chart, the horizontal axis shows training time on a logarithmic scale. The character language model and the SVM are both fitted in about three minutes on a CPU. Qwen takes about four and a half hours on two GPUs.

Qwen is the most accurate model, but it is also by far the most expensive to train. The SVM is about 0.17 percentage points behind, and the character model is about 0.5 percentage points behind, even though neither uses pretraining.

The table below shows inference speed, measured on the 4.1 million PCSS author names. Qwen processes about 13,600 names per second on two A100 GPUs used in parallel. The SVM reaches about 15,200 names per second on a single CPU process, and the character model about 3,400. So the whole list takes around five minutes for Qwen and the SVM, and about twenty minutes for the character model.

Keep in mind that the training time is only the fit of the final models. The SVM also required manual feature design and extra time to build its features.

## **Slide 18 — Where they fail (0:55)**

When we compared the errors, we found that more than 80 percent of them came from class 2 across all three models.

However, the names that each model struggles with are mostly different. Qwen has trouble with Mirna and Paulina, the SVM with Autumn and Pilar, and the character model with Ron and Vladimir. Out of 600 names that at least one model gets wrong, only 18 are wrong for all three.

We found three common reasons for these errors.

The first is unfamiliar Western given names, particularly non-English names or names that resemble Korean syllables.

The second is short surnames that are shared across different cultures. For example, Thomas Ye belongs to class 0, while Vladimir Park belongs to class 2. In these cases, the surname is what determines the class.

The third is incorrect labels. Cuc Lim and Kalpeshkumar Baik are labeled as class 2, but all three models correctly classify them as class 0.

Since the models mostly struggle with different names, one direction for future work would be to combine their predictions.

## **Slide 19 — Real people (0:40)**

Since most of our test samples are synthetic, we also evaluated the models separately on real people's names.

Among the 1,205 real Korean names, all three models achieve an accuracy of 0.998 or higher. Overall, Qwen makes the fewest errors on real names, 13 out of about 6,200. Most of these errors are Chinese names that are classified as Korean.

However, we only have 11 real names in class 2. That's not enough to evaluate how well the models handle actual overseas-Korean names.

We also have a separate binary benchmark consisting of real people's names. On this benchmark, the character language model achieves an F1 of 0.962 and the SVM 0.968. Most of the false positives of the character model are Chinese names. We did not run Qwen on this benchmark.

## **Slide 20 — PCSS run (1:10)**

We also ran all three models on the actual PCSS data, which is 4.1 million author names from DBLP.

Each model classifies a bit more than 96 percent of the names as non-Korean. Under the include policy, Qwen calls about 141,000 names Korean, the SVM 147,000, and the character model 161,000.

About 616,000 of these names already have a score from the external API that PCSS uses now. On those names, Qwen makes the same decision as the API for 99.33 percent, the SVM for 99.12 percent, and the character model for 98.75 percent.

The disagreements go both ways. For Qwen, about 1,000 names are Korean only for the API, and about 3,100 are Korean only for our model. Rachel Lee and Theodore Park are examples of the second kind. Our models put them in class 2, while the API gives them a score just below its threshold. Kim Bruce and Lee Spector are examples of the first kind.

We also compared the three models with each other. About 134,000 names are called Korean by all three, and each pair of models agrees on more than 99.2 percent of the names.

There is one important caveat. The API scores are not ground truth, so agreement is not accuracy. Nobody has reviewed the disagreements, and we picked the examples on the slide by hand.

## **Slide 21 — Limitations (0:40)**

There are several limitations to our experiments.

First, most of our test data is synthetic, and we used the same labeling rules for both training and test data. So the reported performance may not reflect how well the models work in practice.

Second, our test set is balanced across the three classes, while most names in DBLP are non-Korean. We would therefore expect lower precision on the actual data.

We also don't have a human-labeled reference dataset, and our definition of class 2 only covers names where the given name comes first.

Finally, we have no human-labeled evaluation on real author names. For the PCSS data, we only measured agreement with the API, and the API is not ground truth.

## **Slide 22 — Conclusions (0:50)**

To summarize, we built a three-class dataset containing 5.28 million names, along with a shared test set that does not overlap with the training data. We then compared three different approaches using the same evaluation procedure.

All three models achieved a macro F1 of around 0.99. The fine-tuned Qwen model was the most accurate. The linear SVM and the character language model were about 0.2 and 0.5 percentage points behind, with only about three minutes of fitting on a CPU.

One of the most useful findings was the importance of looking at each part of a name separately. For the character model, this single idea improved the class-2 F1 from 0.961 to 0.986.

On 4.1 million real PCSS author names, all three models agree with the external API on about 99 percent of the names that have an API score, and each model processes the whole list in about five to twenty minutes, without any external request.

The remaining errors suggest that many of the difficult cases come from ambiguous naming patterns rather than the choice of model alone.

## **Slide 23 — Closing (0:10) — Mose**

That concludes our presentation. All three models are available in a single repository on the Hugging Face Hub, and the address is on the slide. Thank you for listening, and we're happy to take any questions.