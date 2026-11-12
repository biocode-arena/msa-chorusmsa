# Design card: chorusmsa (msa)

> Algorithmic similarity and reference-relative distinctiveness only. Scores depend on the ontology version and the named reference library; they are not percentages, not evidence of code copying or of access to source code, and an unexplained component is not evidence of novelty. draft ontology, not reviewed by a domain expert

## Resemblance (method level)

| Reference | S at method level | Share of components explained alone |
|---|---|---|
| muscle | 0.500 | 0.500 |
| famsa | 0.577 | 0.625 |
| mafft | 0.719 | 0.889 |
| clustalo | 0.435 | 0.556 |
| kalign | 0.500 | 0.500 |

mafft explains the largest share of this tool's components alone (0.889).

## Outside the library

RUS is 0.000: the slot-weighted share of this tool's components whose method no reference tool uses.

Counting the 4 unmapped items as explained gives RUS 0.000; counting them as unexplained gives 0.281.

The reference tools score 0.083 to 0.357 against each other; this tool is below that range. Leave-one-out RUS of each reference, scored against the other references: muscle 0.083, famsa 0.321, mafft 0.333, clustalo 0.357, kalign 0.250. Each reference is scored against the other 4 references and this tool against all 5, so the two numbers are not on equal terms.

By prior-art tier: published_in_field 0.000, related_in_field 0.000, textbook 0.000, none_recorded 0.000. The tier none_recorded means that the prior-art file records no earlier use; it is not evidence that none exists.

Every component is explained by at least one reference tool.

## Not measured

Design choices with no ontology term. They are in neither the numerator nor the denominator of RUS:

| Slot | Description | Reason |
|---|---|---|
| pairwise_distance | Initial guide distances use length-adjusted sums of capped row masses from blended raw and conditionally projected-profile match-support matrices, before final consistency. | No family/method fits literally: pairwise_alignment_score requires the score or expected accuracy of a full pairwise alignment, whereas this statistic sums marginal row support without selecting an alignment path and is explicitly not a maximum noncrossing path score. It is not aligned-row identity, word matching, approximate string matching or an embedding distance. |
| pairwise_distance | Second-tree distances aggregate a mixture of posterior support and transformed substitution scores over co-aligned residues of the first multiple alignment, with two length normalizations. | The alignment_based family fits the role, but no method fits: alignment_derived_distance specifically requires residue identity, and this is a posterior/substitution support sum rather than identity or a Kimura correction. pairwise_alignment_score instead describes full pairwise alignments of each sequence pair. A new variant cannot repair this method-level mismatch. |
| sequence_weighting | Sequence weights are normalized inverse sums of cubed pairwise similarities, with their products used in profile and refinement scores and their unnormalized values used for projected-profile effective counts. | No family/method fits: these redundancy weights come from the pairwise similarity matrix, not guide-tree branches or distinct-residue frequencies in alignment columns. Neither tree_branch_weights nor position_based_weights describes their derivation. |
| gap_model | Posterior generation sums paths with two insertion classes per direction, residue-property-modulated openings, asymmetric cross-gap weights and special overhang weights; its second component exponentiates two opening/extension cost pairs. | No method covers the executed weighted multi-state gap path sum literally. hmm_transition_gap_model requires transition probabilities, but the verified transition rows are not normalized; the exponential component also has explicit gap costs. generalized_affine requires the lowest of several affine functions, whereas these alternative paths are summed. A single affine function does not describe the resulting combined gap contribution, and the simultaneous terminal-skip weight is not merely an independent terminal opening or extension penalty. |

Slots in which the mapping found no component: pairwise_distance, sequence_weighting, auxiliary_evidence.

This card does not measure the effect of any component on benchmark results.

## Provenance

- Extractor: gpt-6-astra, prompt version extraction_v2, 179 anchors checked against the source.
- Mapper: gpt-6-astra, prompt version mapping_v2.
- Ontology: ontology_v1.yaml, version 1, sha256 0f6b59f18406.
- Reference library: msa_sota_v1 (muscle, famsa, mafft, clustalo, kalign).
- Prior-art file: prior_art_v1.yaml, version 1, status draft.
