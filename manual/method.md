# Method

CAEF grades every building \(b\) of an earthquake \(e\) from its photograph set \(\mathcal{X}_b\). The grade has the values none
(\(y=0\)), light (\(y=1\)), moderate (\(y=2\)), and severe (\(y=3\)). The model predicts the exceedance probabilities
\(P(y_b\geq k)\) for \(k=1,2,3\).

## Component evidence

Each photograph is encoded into 3,200 features with the fixed DINOv2 ViT-L/14 encoder with four register tokens at
\(224\times224\) pixels and the fixed SigLIP so400m encoder at \(384\times384\) pixels. The DINOv2 part concatenates the class
token with the mean patch token. A multinomial logistic regression trained on the damage level
task of PEER Hub ImageNet predicts the probabilities \(\pi_{b,i,j}\) of the levels undamaged, minor, moderate, and heavy. The
photograph exceedance probability for threshold \(k\) is

\[
p_{b,i,k}=\sum_{j=k}^{3}\pi_{b,i,j}.
\]

## Anchored transfer branch

For each threshold, the photograph probabilities of a building are sorted, and the quantile \(Q_{b,k}(q)\) at level \(q\) is
interpolated at the positions \((\ell-0.5)/n_b\), where \(\ell\) is the rank of the photograph. The anchored logit is

\[
a_{b,k}=\log\frac{Q_{b,k}(q)}{1-Q_{b,k}(q)}.
\]

A quantile level close to one reproduces the survey rule of the most damaged elements, while a level below one requires damage
in a share of the photographs. The quantile limits the effect of a few photographs with incorrect probabilities, preserves the
ordering \(a_{b,1}\geq a_{b,2}\geq a_{b,3}\), and is evaluated at positions relative to the number of photographs.

## Supervised MIL branch

An MIL model trained on the graded buildings of previous earthquakes maps the photograph features of a building to three
logits \(m_{b,k}\). The loss is the binary cross-entropy summed over the three thresholds. In this study, the MIL model, its
width, and the number of training epochs were selected for each test earthquake by nested cross-validation, with six
candidate MIL models.

## Event centering and fusion

A model trained on previous surveys learns their grade distribution. In a new earthquake, a change in the grade distribution
adds a constant offset to the logits of every building. CAEF removes any such offset by centering the supervised logits within the earthquake before the
fusion. The fused logit is given by:

\[
z_{b,k}=a_{b,k}+\lambda\left(m_{b,k}-\frac{1}{|\mathcal{B}_e|}\sum_{b'\in\mathcal{B}_e}m_{b',k}\right).
\]

As a result, the mean fused logit of the earthquake equals the mean anchored logit, determined by the component evidence
in the photographs of that earthquake at the selected quantile level. No grade of the new earthquake is required.

## Ordinal output

The three fused logits are sorted in decreasing order, the exceedance probabilities are \(P(y_b\geq k)=\sigma(z_{b,(k)})\), and
the grade probabilities are the differences between consecutive exceedance probabilities. The predicted grade is the median of
the predicted grade distribution, given by:

\[
\hat{y}_b=\sum_{k=1}^{3}\mathbb{I}\left(P(y_b\geq k)>0.5\right).
\]

## Code

| Step | Function |
|---|---|
| Photograph features | `caef.Encoder` |
| Damage level probabilities and exceedance probabilities | `caef.CAEF.photo_levels`, `caef.CAEF.photo_exceedance` |
| Quantile and anchored logits | `hct.model.weighted_quantile`, `hct.model.anchored_logits` |
| MIL models | `hct.baselines.REGISTRY` |
| Event centering and fusion | `caef.CAEF.grade`, `run_hct.event_center` |
