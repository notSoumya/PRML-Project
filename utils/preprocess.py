import re

class TextProcessor:
    def __init__(self):
        self.word2idx = {"<pad>": 0, "<unk>": 1}
        self.idx2word = {0: "<pad>", 1: "<unk>"}
        self.vocab_size = 2

    def clean_text(self, text):
        text = text.lower()
        text = re.sub(r'[^\w\s]', '', text)
        return text

    def build_vocab(self, questions):
        for q in questions:
            words = self.clean_text(q).split()
            for word in words:
                if word not in self.word2idx:
                    self.word2idx[word] = self.vocab_size
                    self.idx2word[self.vocab_size] = word
                    self.vocab_size += 1

    def text_to_sequence(self, text, max_len=10):
        words = self.clean_text(text).split()
        seq = [self.word2idx.get(word, self.word2idx["<unk>"]) for word in words]

        # padding
        if len(seq) < max_len:
            seq += [0] * (max_len - len(seq))
        else:
            seq = seq[:max_len]

        return seq