import numpy as np

from src.common.eval import ndcg_at_10
from src.task1.analysis.single_caption import PROMPT
from scripts.replay_rewrite import evaluate, compare


def test_replay_agrees_with_competition_metric():
    scores=np.array([[.3,.7,.1,.8], [.2,.5,.7,.8], [.1,.4,.5,.9]])
    grades=np.array([[0,2,1,0],[1,0,2,1],[0,0,0,0]])
    expected=[ndcg_at_10(np.argsort(-x),dict(enumerate(y))) for x,y in zip(scores,grades)]
    np.testing.assert_allclose(evaluate(scores,grades),expected)


def test_identical_rankings():
    x=np.arange(30)/30
    stats=compare(x,x)
    assert stats["p"] == 1
    assert stats["low"] == stats["high"] == 0


def test_prompt_is_single():
    assert "exactly one caption" in PROMPT.format(title="Two",query="tap and splash")
    assert "{max_captions}" not in PROMPT
