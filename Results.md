#Results

How to run:
```powershell
pip install -r requirements.txt
#  Run the smoke test
python scripts\run_smoke_suite.py
# corpus from Medium
python scripts\medium_to_corpus.py --username anviwadhwa7 --out data\corpus.txt
python -m train.loop --data data\corpus.txt --max-steps 1200 --eval-interval 100 --eval-iters 5 --batch-size 16 --block-size 256 --n-layer 4 --n-head 4 --n-embd 256 --out-dir experiments\corpus_earlystop
dir experiments\corpus_earlystop
python -m inference.generate --checkpoint experiments\corpus_earlystop\<checkpoint_filename>.pt --prompt "I believe" --max-new-tokens 300
```

The only real unknown left is what `train.loop` names its saved checkpoint — the `dir` command in step 7 will show you the actual filename to plug in.
Learning Steps:
```{'step': 0, 'train_loss': 4.402637004852295, 'val_loss': 4.413659572601318, 'lr': 2.9999999999999997e-06, 'ms_per_step': 10.168968999932986}
{'step': 100, 'train_loss': 2.449876308441162, 'val_loss': 2.5734505653381348, 'lr': 0.0003, 'ms_per_step': 985.5595820001327}
{'step': 200, 'train_loss': 2.358069896697998, 'val_loss': 2.4964866638183594, 'lr': 0.00029453155143795715, 'ms_per_step': 1010.3736200000276}
{'step': 300, 'train_loss': 2.366162061691284, 'val_loss': 2.460514783859253, 'lr': 0.00027856922693220946, 'ms_per_step': 1023.8142879999941}
{'step': 400, 'train_loss': 2.2982730865478516, 'val_loss': 2.4720330238342285, 'lr': 0.0002534061990826135, 'ms_per_step': 1049.9691170000006}
{'step': 500, 'train_loss': 2.2382972240448, 'val_loss': 2.4653985500335693, 'lr': 0.00022108102675525465, 'ms_per_step': 1869.43849400006}
{'step': 600, 'train_loss': 2.1188220977783203, 'val_loss': 2.410259246826172, 'lr': 0.0001842125031668935, 'ms_per_step': 2923.032540999993}
{'step': 700, 'train_loss': 2.0505411624908447, 'val_loss': 2.3212263584136963, 'lr': 0.0001457874968331065, 'ms_per_step': 2338.6681029998}
{'step': 800, 'train_loss': 1.968685507774353, 'val_loss': 2.3163371086120605, 'lr': 0.00010891897324474532, 'ms_per_step': 3010.6095759998425}
{'step': 900, 'train_loss': 1.9389088153839111, 'val_loss': 2.2412543296813965, 'lr': 7.659380091738652e-05, 'ms_per_step': 2949.497892000072}
{'step': 1000, 'train_loss': 1.8577191829681396, 'val_loss': 2.247537612915039, 'lr': 5.1430773067790515e-05, 'ms_per_step': 2761.2923599997885}
{'step': 1100, 'train_loss': 1.8367888927459717, 'val_loss': 2.2161762714385986, 'lr': 3.546844856204287e-05, 'ms_per_step': 2474.0127969998866}
{'step': 1199, 'train_loss': 1.7822237014770508, 'val_loss': 2.207869052886963, 'lr': 3.0000550576730777e-05, 'ms_per_step': 3004.0461990001495}
```

Analysis & Future Work:
The initial configuration specified `--max-steps 10000`, a choice that, in retrospect, assumed more compute time is a substitute for having enough data — a common enough error, if not a particularly instructive one. The run proceeded through 8000 logged steps before the validation curve made the underlying problem impossible to ignore: val loss reached its minimum (~2.12) at step ~1,100 and rose monotonically thereafter, closing at 4.43 — nearly double its best value — while train loss continued its unbroken descent toward 0.048. This is not a subtle signal. It is the textbook definition of a model transitioning from learning to rote memorization of a ten-post, 44,000-character corpus, and it was visible in the logs the entire time, which I mention only because it was.

The correction was to cap training at `--max-steps 1200`, with more frequent evaluation, so the run would terminate somewhere near the generalization optimum rather than 6,800 steps past it. This is not a sophisticated fix. It is the first thing one checks when a loss curve inverts.

However, what it revealed,: the early-stopped checkpoint does not produce fluent, if slightly worse, English. It produces "I believe from an from to the to tho" — output indistinguishable from a model that has learned letter-frequency statistics and nothing resembling grammar or vocabulary. This is worth sitting with, because it means the step count was never the primary variable. A four-layer transformer trained from scratch requires several orders of magnitude more text than ten personal essays provide before it has any prospect of acquiring language structure at all. Stopping earlier prevented memorization; it did not — because it could not — manufacture the data that was never there. The next step, accordingly, is not a hyperparameter adjustment but a dataset one: something on the order of a public corpus (TinyShakespeare, as a baseline sanity check, being the obvious starting point) before any claims about the architecture's competence can be meaningfully evaluated.


According to this retarded transformer, this is apparently how I write:-
I believe from an from to the to tho. This bey osans ve but ondo to frout the consin”
othe han of ishace ophald olon , cophunsh ane owhin lot human indssof. Even it hure it oserilly as man othe — rarow hild ocing. 
This reest nondie, consed, siver an forittion olf thof wather is of to thake the beine on becou
                                                                  ***




