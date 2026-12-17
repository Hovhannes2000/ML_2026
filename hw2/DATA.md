# Данные Дзена

Кочарян Ованес Ромикович

[Архив Дзена из условия задания](https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=0)

Сохраните `zen_dataset.tar.gz` в корне репозитория. Из корня выполните

```bash
mkdir -p hw2/data
tar -xzf zen_dataset.tar.gz --strip-components=1 -C hw2/data \
    zen_dataset/user_ratings.gz zen_dataset/item_meta.gz
```

`user_ratings.gz` содержит словари `trainRatings` и `testRatings`, `item_meta.gz` — заголовки и тексты статей. Ноутбук читает оба CSV в gzip напрямую.

Среди пользователей с ≥20 обучающими оценками и ≥5 лайками выбираются 3 000 с наименьшим BLAKE2b-хешем идентификатора при зерне 42. Их исходные тестовые оценки сохраняются целиком. Разбиения, размер доступного каталога и число исключённых целей приведены в [ноутбуке](experiments.ipynb).
