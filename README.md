# Совмещение кадров

[Открыть HTML с видео](https://vincere-mori.github.io/frame-comparison-iccqtcav/videos.html)

[Открыть блокнот Jupyter](frame-fusion.ipynb)

В HTML можно переключать 200 серий и сразу смотреть видео, PSNR и SSIM. В блокноте расчёт повторяется на тех же кадрах. Для запуска открой `frame-fusion.ipynb` в Jupyter из папки репозитория.

## Данные

- [RLPR v2](data/rlpr.zip) - исходный архив с 200 сериями по 31 кадру. [Страница датасета и авторы](https://data.mendeley.com/datasets/4rs5wpvckz/2), [статья Na и соавторов](https://www.sciencedirect.com/science/article/abs/pii/S1077314225000840), [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).
- [Дорожный пример OpenCV](data/vtest.avi) - исходное видео для последней ячейки. [Источник в OpenCV](https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi), [лицензия](data/opencv-LICENSE.txt).
- [Ролики для HTML](data/videos) - исходные кадры RLPR в MP4 с частотой 10 кадров/с. [Таблица метрик по сериям](data/series-scores.json).
