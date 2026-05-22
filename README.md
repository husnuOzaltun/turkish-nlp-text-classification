"""
Turkish Text Preprocessing Module

Handles Turkish-specific text normalization, stopword removal,
and tokenization for downstream NLP tasks.
"""

import re
import string
from typing import List, Optional


# Common Turkish stopwords (extended list)
TURKISH_STOPWORDS = {
    'bir', 'bu', 'da', 'de', 've', 'ile', 'için', 'ama', 'fakat',
    'ancak', 'çünkü', 'gibi', 'kadar', 'daha', 'en', 'çok', 'az',
    'olan', 'olarak', 'üzerinde', 'sonra', 'önce', 'arasında',
    'tarafından', 'karşı', 'göre', 'her', 'bazı', 'bütün', 'diğer',
    'o', 'şu', 'ben', 'sen', 'biz', 'siz', 'onlar', 'ne', 'nasıl',
    'neden', 'nerede', 'kim', 'hangi', 'mi', 'mı', 'mu', 'mü',
    'ya', 'hem', 'veya', 'ise', 'ki', 'diye', 'bile', 'sadece',
    'yalnız', 'var', 'yok', 'olan', 'oldu', 'olmuş', 'olan',
    'etti', 'edildi', 'edilmiş', 'yapıldı', 'yapılmış', 'değil',
    'şey', 'iç', 'üzere', 'ayrıca', 'böyle', 'öyle', 'şöyle',
    'henüz', 'hâlâ', 'artık', 'zaten', 'elbette', 'belki',
    'hep', 'hiç', 'pek', 'gayet', 'oldukça', 'epey',
}

# Turkish character normalization map
CHAR_NORMALIZE = {
    'â': 'a', 'î': 'i', 'û': 'u',
    '\u0130': 'i',  # İ -> i
}


class TurkishTextPreprocessor:
    """
    End-to-end Turkish text preprocessing pipeline.

    Usage:
        preprocessor = TurkishTextPreprocessor()
        clean = preprocessor.transform('Merhaba dünya! Bu bir test cümlesidir.')
        # Output: 'merhaba dünya test cümlesidir'
    """

    def __init__(
        self,
        remove_stopwords: bool = True,
        remove_numbers: bool = True,
        remove_punctuation: bool = True,
        normalize_chars: bool = True,
        min_word_length: int = 2,
        custom_stopwords: Optional[set] = None,
    ):
        self.remove_stopwords = remove_stopwords
        self.remove_numbers = remove_numbers
        self.remove_punctuation = remove_punctuation
        self.normalize_chars = normalize_chars
        self.min_word_length = min_word_length
        self.stopwords = TURKISH_STOPWORDS.copy()
        if custom_stopwords:
            self.stopwords.update(custom_stopwords)

    def _lowercase_turkish(self, text: str) -> str:
        """Turkish-aware lowercasing (handles İ -> i, I -> ı)."""
        text = text.replace('İ', 'i').replace('I', 'ı')
        return text.lower()

    def _normalize_characters(self, text: str) -> str:
        """Normalize special Turkish characters."""
        for old, new in CHAR_NORMALIZE.items():
            text = text.replace(old, new)
        return text

    def _remove_urls(self, text: str) -> str:
        """Remove URLs from text."""
        return re.sub(r'https?://\S+|www\.\S+', '', text)

    def _remove_mentions_hashtags(self, text: str) -> str:
        """Remove social media mentions and hashtags."""
        text = re.sub(r'@\w+', '', text)
        text = re.sub(r'#\w+', '', text)
        return text

    def _remove_numbers_fn(self, text: str) -> str:
        """Remove all numeric characters."""
        return re.sub(r'\d+', '', text)

    def _remove_punctuation_fn(self, text: str) -> str:
        """Remove punctuation while preserving Turkish chars."""
        turkish_punct = string.punctuation + '""''–—…«»'
        return text.translate(str.maketrans('', '', turkish_punct))

    def _remove_extra_whitespace(self, text: str) -> str:
        """Collapse multiple whitespace into single space."""
        return re.sub(r'\s+', ' ', text).strip()

    def _filter_stopwords(self, tokens: List[str]) -> List[str]:
        """Remove Turkish stopwords from token list."""
        return [t for t in tokens if t not in self.stopwords]

    def _filter_short_words(self, tokens: List[str]) -> List[str]:
        """Remove tokens shorter than min_word_length."""
        return [t for t in tokens if len(t) >= self.min_word_length]

    def transform(self, text: str) -> str:
        """
        Apply full preprocessing pipeline to input text.

        Args:
            text: Raw Turkish text string.

        Returns:
            Cleaned and normalized text string.
        """
        if not text or not isinstance(text, str):
            return ''

        text = self._remove_urls(text)
        text = self._remove_mentions_hashtags(text)
        text = self._lowercase_turkish(text)

        if self.normalize_chars:
            text = self._normalize_characters(text)
        if self.remove_numbers:
            text = self._remove_numbers_fn(text)
        if self.remove_punctuation:
            text = self._remove_punctuation_fn(text)

        text = self._remove_extra_whitespace(text)
        tokens = text.split()

        if self.remove_stopwords:
            tokens = self._filter_stopwords(tokens)

        tokens = self._filter_short_words(tokens)

        return ' '.join(tokens)

    def transform_batch(self, texts: List[str]) -> List[str]:
        """Apply preprocessing to a list of texts."""
        return [self.transform(t) for t in texts]


if __name__ == '__main__':
    preprocessor = TurkishTextPreprocessor()

    samples = [
        'Türkiye ekonomisi 2025 yılında %4.5 büyüme kaydetti.',
        'Galatasaray, Şampiyonlar Ligi\'nde tarihi bir galibiyet aldı!',
        'Yapay zeka ve makine öğrenmesi alanında önemli gelişmeler yaşanıyor.',
        '@kullanici Bu haber çok ilginç! #teknoloji https://example.com',
    ]

    for sample in samples:
        result = preprocessor.transform(sample)
        print(f'Input:  {sample}')
        print(f'Output: {result}')
        print()
