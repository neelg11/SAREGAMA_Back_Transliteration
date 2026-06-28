import os
import kenlm
from indicxlit.en2indic import XlitEngineTransformer_En2Indic

DEFAULT_KLM_PATH = os.path.join(os.path.dirname(os.path.realpath(__file__)), "hindi_lyrics.klm")


class Reranker:
    def __init__(self, lang="hi", beam_width=5, topk=5, klm_path=None, lm_weight=1.0, indic_weight=1.0):
        self.lang = lang
        self.topk = topk
        self.lm_weight = lm_weight
        self.indic_weight = indic_weight

        klm_path = klm_path or DEFAULT_KLM_PATH
        self.lm = kenlm.Model(klm_path)
        self.xlit = XlitEngineTransformer_En2Indic(lang, beam_width=beam_width, rescore=False)

    def transliterate(self, sentence, topk=None, lm_weight=None, indic_weight=None):
        topk = topk or self.topk
        lm_weight = lm_weight or self.lm_weight
        indic_weight = indic_weight or self.indic_weight

        words = sentence.strip().split()
        context = []

        for word in words:
            candidates = self.xlit.translit_word(word, lang_code=self.lang, topk=topk)
            best_word, best_score = None, float("-inf")

            for c in candidates:
                lm_score = self.lm.score(" ".join(context + [c["text"]]), bos=True, eos=False)
                combined = lm_weight * lm_score + indic_weight * c["log2_score"]
                if combined > best_score:
                    best_score, best_word = combined, c["text"]

            context.append(best_word)

        return " ".join(context)
