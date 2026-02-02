from collections import Counter
import numpy as np
import pandas as pd
import re
import nltk
import os
import emoji

class TweetDataset:
    def __init__(self, config=None):
        self.config = config
        self.vocab = None
        
        # 데이터 로드
        self.train_data = self.load_data('train')
        self.test_data = self.load_data('test')

        # 데이터 전처리
        self.train_data = self.Tweet_data_processing(self.train_data)
        self.test_data = self.Tweet_data_processing(self.test_data)

        # 텍스트 벡터화 및 인코딩
        self.train_data = self.vectorize_and_encode(self.train_data, is_train=True)
        self.test_data = self.vectorize_and_encode(self.test_data, is_train=False)
        
        self.save_vectors_to_file()

        # 데이터 분리
        self.X_train, self.y_train = self.split_data(self.train_data)
        self.X_test, self.y_test = self.split_data(self.test_data)

    def save_vectors_to_file(self):
        """
        벡터화된 train_data와 test_data를 텍스트 파일로 저장하는 함수
        """
        # 저장 디렉토리 생성
        save_dir = 'saved_vectors'
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
            
        # train_data의 벡터와 라벨 저장
        X_train = np.array(self.train_data['vector'].tolist())
        y_train = self.train_data['label'].to_numpy()
        
        np.savetxt(f'{save_dir}/X_train_vectors.txt', X_train, fmt='%.1f')
        np.savetxt(f'{save_dir}/y_train_labels.txt', y_train, fmt='%d')
        
        # test_data의 벡터와 라벨 저장
        X_test = np.array(self.test_data['vector'].tolist())
        y_test = self.test_data['label'].to_numpy()
        
        np.savetxt(f'{save_dir}/X_test_vectors.txt', X_test, fmt='%.1f')
        np.savetxt(f'{save_dir}/y_test_labels.txt', y_test, fmt='%d')
        
        print(f"X_train: {X_train.shape}")
        print(f"y_train: {y_train.shape}")
        print(f"X_test: {X_test.shape}")
        print(f"y_test: {y_test.shape}")
    
    def vectorize_and_encode(self, data, is_train):
        # 원핫 벡터화 및 라벨 인코딩
        data = self.one_hot_vectorize(data, is_train)
        data = self.label_encoding(data)
        return data

    def load_data(self, option):
        """
        train, test csv를 load
        """
        if option == 'train':
            data = pd.read_csv('skeleton_code 2/data/train.csv')
        elif option == 'test':
            data = pd.read_csv('skeleton_code 2/data/test.csv')
        else:
            raise ValueError("option은 'train' 혹은 'test' 여야 합니다.")
        return data
    
    def Tweet_data_processing(self, data):
        """
        필요에 따른 텍스트 전처리
        """
        import nltk
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer, PorterStemmer
        from nltk.tokenize import word_tokenize

        # 리소스 다운로드 (최초 실행 시 필요)
        nltk.download('stopwords')
        nltk.download('punkt')
        nltk.download('wordnet')

        stop_words = set(stopwords.words('english'))
        lemmatizer = WordNetLemmatizer()
        stemmer = PorterStemmer()
        special_tokens = {'__HASHTAG__', '__MENTION__'}

        import pandas as pd
        import os
        import kagglehub

        # 1. 캐글에서 슬랭 사전 다운로드
        path = kagglehub.dataset_download("hc1122/slang-dict")
        csv_path = os.path.join(path, "genz_slang.csv")

        # 2. 슬랭 CSV 읽기
        slang_df = pd.read_csv(csv_path)
        slang_df.dropna(inplace=True)

        # 3. 의미 문장에서 첫 단어 추출하여 간단 의미화
        slang_df['simple_meaning'] = slang_df['description'].str.lower().str.extract(r'(\w+)')

        # 4. 딕셔너리로 변환
        slang_dict = dict(zip(slang_df['keyword'].str.lower(), slang_df['simple_meaning']))

        def replace_slang(text):
            words = text.split()
            return ' '.join([slang_dict.get(word, word) for word in words])
        



        def preprocess_text(text):
            # 1. 소문자 변환
            text = text.lower()

            import contractions
            import emoji
            text = contractions.fix(text)
            text = emoji.demojize(text, delimiters=(" "," "))

            

            text = re.sub(r'\{\{USERNAME\}\}', '', text)
            text = re.sub(r'\{\{URL\}\}', '', text)

            

            # 2. 특수문자, URL, 멘션, 숫자 제거
            text = re.sub(r'http\S+|www\S+|https\S+', '', text)
            # 멘션 / 해시태그 단어만 추출
            #tags = re.findall(r'[#@]([\w\d_]+)', text)
            # 원문에서는 __MENTION__ 이런 토큰 제거
            #text = re.sub(r'#(\w+)', r'\1', text)
            #text = re.sub(r'@(\w+)', r'\1', text)



            
            text = re.sub(r'#(\w+)', r'__HASHTAG__ \1', text)
            text = re.sub(r'@(\w+)', r'__MENTION__ \1', text)
            #text = re.sub(r'[^a-z\s]', '', text)  # 알파벳과 공백만 남김
            text = replace_slang(text)

            text = re.sub(r'[^a-z\s]', '', text)  # 알파벳과 공백만 남김

            # 3. 토큰화
            words = word_tokenize(text)

            # 4. 불용어 제거 + 표제어 및 어간 추출
            processed_words = []
            for word in words:
                if word not in stop_words:
                    lemma = lemmatizer.lemmatize(word)
                    stem = stemmer.stem(lemma)
                    processed_words.append(stem)

            # 5. 다시 하나의 문자열로 합치기
            return ' '.join(processed_words)
        data['text'] = data['text'].apply(preprocess_text)

        return data
    
    def label_encoding(self, data):
        label_map = {
        'sports_&_gaming': 0,
        'pop_culture': 1,
        'daily_life': 2,
        'science_&_technology': 3,
        'arts_&_culture': 4,
        'business_&_entrepreneurs': 5
        }
        
        data['label'] = data['label_name'].map(label_map)
        
        return data
    
    def one_hot_vectorize(self, data, is_train=True):
        """
        원핫 인코딩 방식으로 텍스트 벡터화
        """
        # 최대 feature, 최소 빈도 설정 (필요에 따라 조정)
        max_features = 10000
        min_frequency = 1
        if is_train:
            # 훈련 데이터에서 단어 빈도 계산
            words = [word for text in data['text'] for word in text.split()]
            word_counts = Counter(words)
            
            # max_features 제한을 적용한 vocabulary 생성
            sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
            limited_words = sorted_words[:max_features]
            
            # 단어에 인덱스 할당
            self.vocab = {word: idx for idx, (word, _) in enumerate(limited_words) if word_counts[word] >= min_frequency}
            
            print(f"Vocabulary size: {len(self.vocab)} words")
            
        # 단어에 대응하는 인덱스 매핑 사전
        vocab_index = {word: idx for idx, word in enumerate(self.vocab)}
        
        # 원핫 벡터를 저장할 배열 초기화
        one_hot_vectors = np.zeros((len(data), len(vocab_index)))
        
        # 각 텍스트에 대해 원핫 벡터 생성
        for i, text in enumerate(data['text']):
            for word in text.split():
                if word in vocab_index:  # vocab 사전에 단어가 존재하는 경우
                    # 단어에 해당하는 인덱스를 찾아 원핫 벡터 업데이트
                    one_hot_vectors[i, vocab_index[word]] = 1
        
        # 벡터화된 데이터를 'vector' 열에 할당
        data['vector'] = list(one_hot_vectors)
        

        return data
    
    def split_data(self, data):
        """
        데이터를 특성(X)과 라벨(y)로 분리
        """
        X = np.array(data['vector'].tolist())
        y = data['label'].to_numpy()
        y = y.reshape(len(y),)
        
        return X, y
    