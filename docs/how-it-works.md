# How kvdrift works

## The test

Each document is a list of facts such as "The magic number for amber-falcon is
4821973", padded with filler to the wanted length. More facts make the task
harder. By default (`facts = "auto"`) kvdrift first tries the uncompressed server
on separate documents and takes the largest number of facts at which it still
scores 75%. If it never gets there, kvdrift uses its best setting, as long as that
is above 40%. Otherwise it leaves the length out, and the report says so.
The compressed servers play no part in that choice.

Questions follow the document. The `one` task asks for one fact, `list` for five in a
row. Later items in `list` are looked up while generating, so they exercise the
decode kernel, which is often different code from the prefill kernel.

## The numbers

"First-token prob" is the average probability the model put on the right first
token. It usually moves before answers start to flip. An interval that stays above
zero means the compressed cache really is less sure of itself, even if the answers
still come out right.

With several lengths, the `all` rows pool them. Decide before a run which row you
will judge by: picking the most striking row afterwards finds effects in noise.

## The statistics

- Both variants get byte-identical prompts, checked by hash, and answers are
  compared pair by pair.
- Questions about the same document are not independent. The interval is the
  wider of a t interval over documents and an exact interval over questions.
- The error rate is split across every row in the report, so adding lengths or
  variants does not add false alarms.
- Run the baseline twice, as `configs/rtx5060.toml` does. If the second copy is not `OK`,
  do not trust the other rows.
- In simulation, with 6 rows and 20 documents of 10 answers, a 25% flip rate is
  flagged almost every time, an 8% rate is mostly `INCONCLUSIVE`, and a 3% rate
  is never flagged. With 50 answers per document, 8% is flagged 85% of the time
  and 3% passes 90% of the time. Raising `per_doc` is cheap, because the server
  caches each document; raising `docs` costs more but adds independent evidence.

## Predicting trouble without a GPU

`tools/round_cache_on_cpu.py` rounds a model's cache by hand on the CPU, with no
inference server. It takes a few minutes for a small model and shows whether a number
format alone breaks it. It needs `torch` and `transformers`, which kvdrift itself does
not. Its prompts are short, so passing does not show that long prompts are safe.

## The limits

The task is synthetic retrieval. It is a sensitive probe of whether the cache still
holds what was written, not a measure of overall model quality.
