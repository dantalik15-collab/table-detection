"""
Прототип системы детекции уборки столиков по видео.

Пайплайн:
1. Пользователь выбирает ROI (область столика) на первом кадре
2. YOLOv8n детектирует людей в каждом кадре
3. Проверяется пересечение bbox людей с ROI столика
4. Ведётся лог состояний: EMPTY / APPROACH / OCCUPIED
5. По логу считается аналитика: время между уходом и приходом
6. На видео рисуется bbox столика с цветовой индикацией

Три состояния:
- EMPTY    — никого в зоне столика
- APPROACH — человек появился в зоне после периода пустоты (подход к столу)
- OCCUPIED — человек находится в зоне достаточно долго (сел за стол)

Запуск:
    python main.py --video video2.mp4
    python main.py --video video2.mp4 --roi 100,200,300,150   # без интерактивного выбора
"""

import argparse
import time
from pathlib import Path

import cv2
import pandas as pd
from ultralytics import YOLO


# ─────────────────────────── КОНФИГУРАЦИЯ ───────────────────────────

# Класс "person" в COCO = 0
PERSON_CLASS_ID = 0

# Минимальная уверенность детекции
CONFIDENCE_THRESHOLD = 0.35

# Сколько секунд человек должен отсутствовать, чтобы считать стол пустым
# (защита от кратковременных «мерцаний» детекции)
EMPTY_GRACE_PERIOD_SEC = 3.0

# Сколько секунд человек должен находиться в зоне,
# чтобы перейти из APPROACH в OCCUPIED (сел за стол)
OCCUPIED_THRESHOLD_SEC = 15.0

# Цвета BGR
COLOR_EMPTY = (0, 200, 0)  # зелёный  — стол пуст
COLOR_APPROACH = (0, 180, 255)  # оранжевый — подход к столу
COLOR_OCCUPIED = (0, 0, 220)  # красный  — стол занят
COLOR_PERSON_BOX = (255, 180, 0)  # голубой  — bbox человека


# ──────────────────────── ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ────────────────────


def overlap_area_ratio(person_box, table_roi):
    """
    Какая доля площади person_box попадает в table_roi.
    Возвращает float от 0.0 до 1.0.
    """
    ax, ay, aw, ah = person_box
    bx, by, bw, bh = table_roi

    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax + aw, bx + bw)
    iy2 = min(ay + ah, by + bh)

    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0

    inter_area = (ix2 - ix1) * (iy2 - iy1)
    person_area = aw * ah
    if person_area == 0:
        return 0.0

    return inter_area / person_area


def parse_roi_string(roi_str):
    """Парсит строку 'x,y,w,h' в кортеж."""
    parts = [int(x.strip()) for x in roi_str.split(",")]
    if len(parts) != 4:
        raise ValueError("ROI должен быть в формате: x,y,w,h")
    return tuple(parts)


def format_seconds(sec):
    """Форматирует секунды в MM:SS."""
    m, s = divmod(int(sec), 60)
    return f"{m:02d}:{s:02d}"


def get_state_color(state):
    """Возвращает цвет BGR для текущего состояния."""
    if state == "OCCUPIED":
        return COLOR_OCCUPIED
    elif state == "APPROACH":
        return COLOR_APPROACH
    else:
        return COLOR_EMPTY


# ──────────────────────── ОСНОВНОЙ ПАЙПЛАЙН ─────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Детекция уборки столиков по видео (YOLO + OpenCV)"
    )
    parser.add_argument(
        "--video", required=True, help="Путь к видеофайлу (например, video2.mp4)"
    )
    parser.add_argument(
        "--roi",
        default=None,
        help="Координаты столика: x,y,w,h. Если не указано — интерактивный выбор.",
    )
    parser.add_argument(
        "--output",
        default="output.mp4",
        help="Имя выходного видеофайла (по умолчанию output.mp4)",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Показывать видео в реальном времени (окно OpenCV)",
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="Путь к модели YOLO (по умолчанию yolov8n.pt, скачается автоматически)",
    )
    args = parser.parse_args()

    # ── 1. Загрузка видео ──
    video_path = Path(args.video)
    if not video_path.exists():
        print(f"[ОШИБКА] Файл не найден: {video_path}")
        return

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[ОШИБКА] Не удалось открыть видео: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"[INFO] Видео: {video_path.name}")
    print(
        f"[INFO] Разрешение: {width}x{height}, FPS: {fps:.1f}, кадров: {total_frames}"
    )
    print(f"[INFO] Длительность: {format_seconds(total_frames / fps)}")

    # ── 2. Выбор ROI столика ──
    if args.roi:
        table_roi = parse_roi_string(args.roi)
        print(f"[INFO] ROI из аргумента: {table_roi}")
    else:
        ret, first_frame = cap.read()
        if not ret:
            print("[ОШИБКА] Не удалось прочитать первый кадр")
            return

        print("[INFO] Выберите область столика мышью, затем нажмите ENTER или SPACE")
        table_roi = cv2.selectROI("Выберите столик", first_frame, showCrosshair=True)
        cv2.destroyWindow("Выберите столик")

        if table_roi[2] == 0 or table_roi[3] == 0:
            print("[ОШИБКА] ROI не выбран")
            return

        # Перемотка видео на начало
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    print(
        f"[INFO] ROI столика: x={table_roi[0]}, y={table_roi[1]}, "
        f"w={table_roi[2]}, h={table_roi[3]}"
    )

    # ── 3. Загрузка YOLO ──
    print(f"[INFO] Загрузка модели {args.model}...")
    model = YOLO(args.model)
    print("[INFO] Модель загружена")

    # ── 4. Подготовка записи результата ──
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_writer = cv2.VideoWriter(args.output, fourcc, fps, (width, height))

    # ── 5. Основной цикл обработки ──
    events = []  # список событий для DataFrame
    current_state = None  # "EMPTY", "APPROACH" или "OCCUPIED"
    last_person_seen_time = 0.0  # когда последний раз видели человека в ROI
    approach_start_time = None  # когда человек впервые появился (начало APPROACH)
    frame_idx = 0

    print("[INFO] Обработка видео...")
    print(f"[INFO] Порог перехода APPROACH → OCCUPIED: {OCCUPIED_THRESHOLD_SEC} сек")
    t_start = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        current_time_sec = frame_idx / fps

        # ── Детекция людей через YOLO ──
        results = model(frame, verbose=False, conf=CONFIDENCE_THRESHOLD)

        # Собираем bbox-ы только людей (class 0)
        person_in_roi = False
        person_boxes = []

        for result in results:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                if cls_id != PERSON_CLASS_ID:
                    continue

                # Координаты bbox
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                bx, by, bw, bh = int(x1), int(y1), int(x2 - x1), int(y2 - y1)
                conf = float(box.conf[0])

                person_boxes.append((bx, by, bw, bh, conf))

                # Проверяем пересечение с ROI столика
                # Достаточно 15% пересечения, чтобы считать человека «у столика»
                if overlap_area_ratio((bx, by, bw, bh), table_roi) > 0.15:
                    person_in_roi = True

        # ── Логика трёх состояний ──
        if person_in_roi:
            last_person_seen_time = current_time_sec

        # Проверяем, есть ли человек с учётом grace period
        time_since_last_seen = current_time_sec - last_person_seen_time
        person_present = person_in_roi or (
            time_since_last_seen < EMPTY_GRACE_PERIOD_SEC
        )

        # Определяем новое состояние
        if not person_present:
            # Никого нет уже дольше grace period → стол пуст
            new_state = "EMPTY"
            approach_start_time = None
        else:
            # Человек в зоне (или был недавно)
            if current_state == "EMPTY" or current_state is None:
                # Только что появился после пустоты → подход к столу
                new_state = "APPROACH"
                if approach_start_time is None:
                    approach_start_time = current_time_sec
            elif current_state == "APPROACH":
                # Уже в состоянии APPROACH — проверяем, пора ли перейти в OCCUPIED
                if approach_start_time is not None:
                    time_in_zone = current_time_sec - approach_start_time
                    if time_in_zone >= OCCUPIED_THRESHOLD_SEC:
                        new_state = "OCCUPIED"
                    else:
                        new_state = "APPROACH"
                else:
                    new_state = "APPROACH"
            elif current_state == "OCCUPIED":
                # Уже OCCUPIED — остаёмся
                new_state = "OCCUPIED"
            else:
                new_state = "APPROACH"

        # ── Фиксация смены состояния ──
        if new_state != current_state:
            event = {
                "frame": frame_idx,
                "time_sec": round(current_time_sec, 2),
                "time_fmt": format_seconds(current_time_sec),
                "event": new_state,
                "prev_state": current_state if current_state else "START",
            }
            events.append(event)

            if current_state is not None:
                print(
                    f"  [{event['time_fmt']}] {current_state} → {new_state} "
                    f"(кадр {frame_idx})"
                )

            current_state = new_state

        # ── Визуализация ──
        # Рисуем ROI столика с цветом по состоянию
        rx, ry, rw, rh = table_roi
        color = get_state_color(current_state)
        cv2.rectangle(frame, (rx, ry), (rx + rw, ry + rh), color, 3)

        # Подпись состояния
        label = current_state if current_state else "INIT"
        label_bg_y = max(ry - 35, 0)
        cv2.rectangle(frame, (rx, label_bg_y), (rx + 200, label_bg_y + 30), color, -1)
        cv2.putText(
            frame,
            label,
            (rx + 5, label_bg_y + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        # Если APPROACH — показываем таймер до OCCUPIED
        if current_state == "APPROACH" and approach_start_time is not None:
            elapsed_in_zone = current_time_sec - approach_start_time
            remaining = max(0, OCCUPIED_THRESHOLD_SEC - elapsed_in_zone)
            timer_text = f"OCCUPIED in: {remaining:.0f}s"
            cv2.putText(
                frame,
                timer_text,
                (rx + 5, ry + rh + 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                COLOR_APPROACH,
                2,
            )

        # Рисуем bbox-ы людей
        for bx, by, bw, bh, conf in person_boxes:
            cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), COLOR_PERSON_BOX, 2)
            cv2.putText(
                frame,
                f"person {conf:.0%}",
                (bx, by - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                COLOR_PERSON_BOX,
                1,
            )

        # Таймкод
        cv2.putText(
            frame,
            format_seconds(current_time_sec),
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )

        out_writer.write(frame)

        # Показ в реальном времени (если --show)
        if args.show:
            cv2.imshow("Table Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("[INFO] Прервано пользователем")
                break

        frame_idx += 1

        # Прогресс каждые 500 кадров
        if frame_idx % 500 == 0:
            pct = frame_idx / total_frames * 100
            print(f"  ... обработано {frame_idx}/{total_frames} кадров ({pct:.0f}%)")

    elapsed = time.time() - t_start
    print(
        f"[INFO] Обработка завершена за {elapsed:.1f} сек "
        f"({frame_idx / elapsed:.0f} кадров/сек)"
    )

    cap.release()
    out_writer.release()
    cv2.destroyAllWindows()

    # ── 6. Аналитика ──
    print("\n" + "=" * 60)
    print("АНАЛИТИКА")
    print("=" * 60)

    df = pd.DataFrame(events)

    if df.empty:
        print("[INFO] Событий не обнаружено.")
        return

    print(f"\nВсего событий: {len(df)}")
    print(f"\nЛог событий:")
    print(df.to_string(index=False))

    # Считаем время между EMPTY → APPROACH (время простоя стола)
    gaps = []
    empty_start = None

    for _, row in df.iterrows():
        if row["event"] == "EMPTY":
            empty_start = row["time_sec"]
        elif row["event"] == "APPROACH" and empty_start is not None:
            gap = row["time_sec"] - empty_start
            gaps.append(gap)
            empty_start = None

    if gaps:
        gap_df = pd.DataFrame({"gap_seconds": gaps})
        avg_gap = gap_df["gap_seconds"].mean()
        min_gap = gap_df["gap_seconds"].min()
        max_gap = gap_df["gap_seconds"].max()

        print(f"\nВремя простоя стола (EMPTY → следующий подход):")
        print(f"  Количество подходов: {len(gaps)}")
        print(f"  Среднее:  {avg_gap:.1f} сек ({format_seconds(avg_gap)})")
        print(f"  Минимум:  {min_gap:.1f} сек ({format_seconds(min_gap)})")
        print(f"  Максимум: {max_gap:.1f} сек ({format_seconds(max_gap)})")
    else:
        print("\nНедостаточно данных для расчёта времени простоя.")

    # Считаем, сколько подходов привели к реальной посадке (OCCUPIED)
    approach_count = len(df[df["event"] == "APPROACH"])
    occupied_count = len(df[df["event"] == "OCCUPIED"])
    print(f"\n  Всего подходов (APPROACH): {approach_count}")
    print(f"  Из них привели к посадке (OCCUPIED): {occupied_count}")
    if approach_count > 0:
        conversion = occupied_count / approach_count * 100
        print(f"  Конверсия подход → посадка: {conversion:.0f}%")

    # ── 7. Сохранение отчёта ──
    report_path = Path(args.output).stem + "_report.csv"
    df.to_csv(report_path, index=False)
    print(f"\n[INFO] Лог событий сохранён в {report_path}")
    print(f"[INFO] Видео с визуализацией сохранено в {args.output}")


if __name__ == "__main__":
    main()
