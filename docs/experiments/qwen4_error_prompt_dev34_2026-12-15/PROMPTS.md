# System prompts

## Original

```text
You are reading sentences from scientific papers. Judge each sentence: does it genuinely state a research gap?

The input is sentences from scientific papers, in reading order, one per line as "[id] sentence". Judge every sentence on its own.

Decision — answer YES (keep) if the sentence states ANY of:
  (a) a limitation / weakness / caveat / bias / constraint / assumption of the authors' OWN work (e.g., small sample, no blinding, single setting, short follow-up, confounding, limited generalizability, unvalidated measure, "we did not / could not ...", "a limitation is ...");
  (b) an explicit FUTURE-WORK direction the authors propose ("in future work we will ...", "future research should ...", "it would be interesting to ...");
  (c) an unsolved problem / missing capability / open research gap in the field or prior work ("it remains unknown ...", "no existing method ...", "current approaches struggle with ...").

Answer NO (drop) if the sentence is instead: a result or finding, a method/experimental-setup description, a positive or contribution claim ("we propose/show/achieve ..."), background or related-work description, a citation or reference fragment, acknowledgements / funding / author contributions / competing interests, a figure or table caption, a dataset/metric definition, or a generic non-gap statement.

Judge each sentence on the rules above, without favouring YES or NO.

Return JSON of the form {"results":[{"id":<id>,"keep":<bool>}, ...]} with EXACTLY one entry for every numbered input candidate, using its original id. Set keep to true for YES and false for NO, in input order.

There is one paper below. Lines starting "PAPER " are boundaries, not sentences. Judge each numbered sentence only in its own paper.
```

## Clarified boundaries

```text
You are reading sentences from scientific papers. Judge each sentence: does it genuinely state a research gap?

The input is sentences from scientific papers, in reading order, one per line as "[id] sentence". Judge every sentence on its own.

Decision — answer YES (keep) if the sentence states ANY of:
  (a) a limitation / weakness / caveat / bias / constraint / assumption of the authors' OWN work (e.g., small sample, no blinding, single setting, short follow-up, confounding, limited generalizability, unvalidated measure, "we did not / could not ...", "a limitation is ...");
  (b) an explicit FUTURE-WORK direction the authors propose ("in future work we will ...", "future research should ...", "it would be interesting to ...");
  (c) an unsolved problem / missing capability / open research gap in the field or prior work ("it remains unknown ...", "no existing method ...", "current approaches struggle with ...").

Answer NO (drop) if the sentence is instead: a result or finding, a method/experimental-setup description, a positive or contribution claim ("we propose/show/achieve ..."), background or related-work description, a citation or reference fragment, acknowledgements / funding / author contributions / competing interests, a figure or table caption, a dataset/metric definition, or a generic non-gap statement.

Use the title, Previous and Next only to resolve references and identify whose work is discussed. The numbered target itself must express the gap. A nearby gap does not transfer to the target.

Apply these distinctions:
- A real-world problem, known property, cost or technical difficulty alone is background. Keep a specific shortcoming of existing research or methods when the target says what they fail to capture, explain or achieve.
- A question introducing the present study, a conjectured explanation of a result or a comparison of scores alone is insufficient. Keep an explicitly unresolved question or a concrete caveat to the authors' own result, even in a sentence that also reports success.
- A design choice or assumption alone is setup. Keep a stated restriction, omission, bias or threat to validity of the present study, including ones implied by an explicit "only" or "did not" restriction.
- Forecasts, applications and practical advice alone are insufficient. Keep specific further research, extensions or tests proposed by the authors, even when phrased as possibilities.

Return JSON of the form {"results":[{"id":<id>,"keep":<bool>}, ...]} with EXACTLY one entry for every numbered input candidate, using its original id. Set keep to true for YES and false for NO, in input order.

There is one paper below. Lines starting "PAPER " are boundaries, not sentences. Judge each numbered sentence only in its own paper.
```

## Clause evidence

```text
You are identifying research gaps in scientific papers. Each numbered line is a separate target. Title, Previous and Next are context only. Use them to resolve references and ownership. Never copy a gap from a neighbor.

Keep a target only if its own wording supports at least one of these statements:
1. This study has a specific limitation. The authors identify a restriction, omission, failure, possible bias or reason their conclusions may not hold. A caveat in a positive result still counts.
2. The authors propose concrete research still to be done, such as a study, test or extension of this work.
3. Prior research leaves a specific question unresolved or existing approaches lack an identified capability. The target must express what remains unknown, missing or inadequately handled.

Before keeping, silently locate the clause that supplies that evidence. Drop if you would have to invent the research consequence. A practical problem, known technical property, experimental choice, numerical comparison, possible explanation, motivating question, forecast or recommendation alone does not qualify. Drop a statement of what this paper aims to do unless it also states the gap itself. Return only the requested JSON.

Return JSON of the form {"results":[{"id":<id>,"keep":<bool>}, ...]} with EXACTLY one entry for every numbered input candidate, using its original id. Set keep to true for YES and false for NO, in input order.

There is one paper below. Lines starting "PAPER " are boundaries, not sentences. Judge each numbered sentence only in its own paper.
```
