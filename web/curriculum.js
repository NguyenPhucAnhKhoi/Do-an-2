/**
 * SIGNTYPE — Giáo trình Ngôn ngữ Ký hiệu Tiếng Việt (VSL 22 chữ cái không dấu)
 * Cấu trúc 4 Chặng — 12 Bài học tiến dần từ 0 đến thành thạo (mỗi bài chỉ học thêm 2-3 chữ mới,
 * lồng ghép từ tiếng Việt có nghĩa ngay từ Bài 3 theo nguyên tắc Spaced Repetition).
 */

export const VSL_LETTERS = [
  "A", "B", "C", "D", "E", "G", "H", "I", "K", "L",
  "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "X", "Y",
];

/**
 * Trạng thái 5 ngón tay: [Cái, Trỏ, Giữa, Áp út, Út]
 * Giá trị: "up" (Thẳng) | "curl" (Cong) | "hook" (Móc) | "fist" (Nắm) | "out" (Mở rộng) | "touch" (Chạm)
 */
export const FINGER_NAMES = ["Cái", "Trỏ", "Giữa", "Áp út", "Út"];

export const FINGER_STATE_LABELS = {
  up: "Thẳng",
  out: "Duỗi mở",
  curl: "Uốn cong",
  hook: "Gập móc",
  touch: "Chạm tròn",
  fist: "Nắm gọn",
};

export const LETTER_INFO = {
  A: {
    group: "Cơ bản",
    wrist: "Thẳng đứng",
    pose: "../assets/pose_sample/A.png",
    fingers: ["up", "fist", "fist", "fist", "fist"],
    cue: "Nắm chặt 4 ngón, ngón cái áp sát cạnh ngón trỏ dựng thẳng.",
    steps: [
      "Giữ cổ tay thẳng đứng, lòng bàn tay hướng thẳng về phía camera.",
      "Cuộn chặt 4 ngón (trỏ, giữa, áp út, út) gọn vào lòng bàn tay.",
      "Duỗi thẳng ngón cái và ép sát bên cạnh ngoài của ngón trỏ, hướng lên trên.",
    ],
  },
  B: {
    group: "Cơ bản",
    wrist: "Thẳng đứng",
    pose: "../assets/pose_sample/B.png",
    fingers: ["fist", "up", "up", "up", "up"],
    cue: "4 ngón duỗi thẳng khép kín vào nhau, ngón cái gập ngang lòng bàn tay.",
    steps: [
      "Mở thẳng bàn tay, hướng lòng bàn tay thẳng về camera.",
      "Ép khít 4 ngón (trỏ, giữa, áp út, út) sát vào nhau, không để hở khe.",
      "Gập ngón cái nằm ngang áp sát vào phần dưới lòng bàn tay.",
    ],
  },
  C: {
    group: "Cơ bản",
    wrist: "Nghiêng 3/4",
    pose: "../assets/pose_sample/C.png",
    fingers: ["curl", "curl", "curl", "curl", "curl"],
    cue: "Uốn cong đều 5 ngón tạo hình chữ C mở, xoay nhẹ lòng bàn tay về camera.",
    steps: [
      "Xoay nhẹ cổ tay góc 3/4 sao cho camera nhìn thấy rõ lòng bàn tay.",
      "Khép 4 ngón lại và uốn cong đều thành vòng cung trên của chữ C.",
      "Cong ngón cái phía dưới đối diện 4 ngón, giữ khoảng trống mở rõ ở giữa.",
    ],
  },
  O: {
    group: "Cơ bản",
    wrist: "Nghiêng 3/4",
    pose: "../assets/pose_sample/O.png",
    fingers: ["touch", "touch", "touch", "touch", "touch"],
    cue: "Khép kín 4 đầu ngón chạm đầu ngón cái tạo thành vòng tròn O rõ nét.",
    steps: [
      "Bắt đầu từ dáng chữ C nghiêng góc 3/4 về phía camera.",
      "Uốn sâu thêm cả 4 ngón trên xuống chạm khít vào đầu ngón cái.",
      "Tạo thành vòng tròn chữ O kín rõ ràng, không để hở khe như chữ C.",
    ],
  },
  L: {
    group: "Ngón tách",
    wrist: "Thẳng đứng",
    pose: "../assets/pose_sample/L.png",
    fingers: ["out", "up", "fist", "fist", "fist"],
    cue: "Ngón trỏ dựng thẳng + ngón cái duỗi ngang tạo góc vuông 90°.",
    steps: [
      "Hướng lòng bàn tay thẳng về camera, giữ cổ tay thẳng.",
      "Nắm chặt 3 ngón (giữa, áp út, út) vào lòng bàn tay.",
      "Dựng thẳng ngón trỏ lên trên và duỗi căng ngón cái sang ngang tạo góc 90°.",
    ],
  },
  I: {
    group: "Ngón tách",
    wrist: "Thẳng đứng",
    pose: "../assets/pose_sample/I.png",
    fingers: ["fist", "fist", "fist", "fist", "up"],
    cue: "Chỉ dựng thẳng ngón út, 3 ngón còn lại nắm gọn, ngón cái giữ phía trước.",
    steps: [
      "Hướng lòng bàn tay về camera, nắm chặt 3 ngón (trỏ, giữa, áp út).",
      "Gập ngón cái ngang phía trước để giữ gọn 3 ngón đang nắm.",
      "Chỉ dựng thẳng duy nhất ngón út hướng lên trên.",
    ],
  },
  Y: {
    group: "Ngón tách",
    wrist: "Thẳng đứng",
    pose: "../assets/pose_sample/Y.png",
    fingers: ["out", "fist", "fist", "fist", "out"],
    cue: "Duỗi căng ngón cái và ngón út sang hai bên (dáng Shaka), 3 ngón giữa nắm chặt.",
    steps: [
      "Nắm chặt 3 ngón ở giữa (trỏ, giữa, áp út) vào lòng bàn tay.",
      "Duỗi rộng ngón cái và ngón út hướng ra hai bên đối xứng.",
      "Giữ lòng bàn tay hướng thẳng về camera để thấy rõ dáng chữ Y.",
    ],
  },
  D: {
    group: "Hình khối",
    wrist: "Thẳng đứng",
    pose: "../assets/pose_sample/D.png",
    fingers: ["touch", "up", "touch", "touch", "touch"],
    cue: "Ngón trỏ dựng thật thẳng, 3 ngón còn lại cong chạm ngón cái thành vòng dưới.",
    steps: [
      "Dựng thẳng hoàn toàn ngón trỏ hướng lên trên (không gập móc).",
      "Uốn cong 3 ngón còn lại (giữa, áp út, út) chạm vào đầu ngón cái.",
      "Tạo hình vòng tròn nhỏ phía dưới giống nét cong của chữ d thường.",
    ],
  },
  E: {
    group: "Hình khối",
    wrist: "Thẳng đứng",
    pose: "../assets/pose_sample/E.png",
    fingers: ["fist", "curl", "curl", "curl", "curl"],
    cue: "4 ngón co gập đều hướng xuống, ngón cái gập ngang sát dưới các đầu ngón.",
    steps: [
      "Hướng lòng bàn tay thẳng về camera, giữ cổ tay thẳng.",
      "Gập ngang ngón cái áp vào phần dưới lòng bàn tay.",
      "Co gập 4 ngón trên thành dáng vuốt sao cho các đầu ngón chạm nhẹ phía trên ngón cái.",
    ],
  },
  U: {
    group: "Hai ngón",
    wrist: "Thẳng đứng",
    pose: "../assets/pose_sample/U.png",
    fingers: ["fist", "up", "up", "fist", "fist"],
    cue: "Ngón trỏ và ngón giữa dựng thẳng ép khít nhau (không tách chữ V).",
    steps: [
      "Nắm gọn ngón áp út và ngón út, dùng ngón cái giữ ngang phía trước.",
      "Dựng thẳng cả ngón trỏ và ngón giữa hướng lên trên.",
      "Ép hai ngón khít sát song song vào nhau để phân biệt với chữ V.",
    ],
  },
  V: {
    group: "Hai ngón",
    wrist: "Thẳng đứng",
    pose: "../assets/pose_sample/V.png",
    fingers: ["fist", "out", "out", "fist", "fist"],
    cue: "Ngón trỏ và ngón giữa dựng thẳng mở rộng rõ hình chữ V.",
    steps: [
      "Nắm gọn ngón áp út và ngón út, giữ bằng ngón cái phía trước.",
      "Dựng thẳng ngón trỏ và ngón giữa hướng lên trên.",
      "Tách rộng hai ngón tạo góc chữ V rõ ràng, lòng bàn tay hướng thẳng camera.",
    ],
  },
  H: {
    group: "Hai ngón",
    wrist: "Nghiêng 3/4",
    pose: "../assets/pose_sample/H.png",
    fingers: ["fist", "up", "out", "fist", "fist"],
    cue: "Xoay cổ tay góc 3/4, ngón trỏ và ngón giữa duỗi mở xiên sang một bên.",
    steps: [
      "Xoay nhẹ cổ tay góc 3/4 (không hướng phẳng trực diện như chữ V).",
      "Nắm gọn ngón áp út, ngón út và ngón cái vào lòng bàn tay.",
      "Duỗi thẳng ngón trỏ lên và tách ngón giữa xiên rõ sang bên.",
    ],
  },
  K: {
    group: "Hai ngón",
    wrist: "Thẳng đứng",
    pose: "../assets/pose_sample/K.png",
    fingers: ["touch", "up", "out", "fist", "fist"],
    cue: "Ngón trỏ dựng thẳng lên, ngón giữa tách ngang, ngón cái tựa gần gốc giữa.",
    steps: [
      "Nắm gọn ngón áp út và ngón út vào lòng bàn tay.",
      "Dựng thẳng ngón trỏ lên trên, đồng thời duỗi ngón giữa xiên rộng sang ngang.",
      "Đặt đầu ngón cái tựa vào khoảng giữa gốc ngón trỏ và ngón giữa.",
    ],
  },
  T: {
    group: "Hình khối",
    wrist: "Thẳng đứng",
    pose: "../assets/pose_sample/T.png",
    fingers: ["touch", "touch", "up", "up", "up"],
    cue: "Dáng OK: ngón cái chạm ngón trỏ thành vòng tròn, 3 ngón còn lại dựng thẳng.",
    steps: [
      "Chạm đầu ngón cái và đầu ngón trỏ vào nhau tạo thành vòng tròn kín.",
      "Dựng thẳng 3 ngón còn lại (giữa, áp út, út) lên trên, hơi tách nhẹ.",
      "Hướng lòng bàn tay thẳng về phía camera (dáng OK đặc trưng của VSL).",
    ],
  },
  G: {
    group: "Chỉ ngang",
    wrist: "Xoay ngang",
    pose: "../assets/pose_sample/G.png",
    fingers: ["out", "out", "fist", "fist", "fist"],
    cue: "Xoay cổ tay nằm ngang, ngón trỏ chỉ thẳng sang bên, ngón cái song song.",
    steps: [
      "Xoay cổ tay 90° sang ngang so với chiều thẳng đứng.",
      "Nắm gọn 3 ngón (giữa, áp út, út) vào lòng bàn tay.",
      "Duỗi thẳng ngón trỏ chỉ sang ngang, ngón cái đặt song song phía dưới.",
    ],
  },
  R: {
    group: "Chỉ ngang",
    wrist: "Xoay ngang",
    pose: "../assets/pose_sample/R.png",
    fingers: ["fist", "out", "out", "fist", "fist"],
    cue: "Ngón trỏ và ngón giữa khép sát chỉ thẳng nằm ngang sang một bên.",
    steps: [
      "Xoay cổ tay nằm ngang, nắm gọn ngón áp út, ngón út và ngón cái.",
      "Duỗi thẳng cả ngón trỏ và ngón giữa chỉ sang ngang.",
      "Giữ hai ngón khép sát song song nằm ngang (giống chữ U xoay ngang 90°).",
    ],
  },
  S: {
    group: "Chỉ ngang",
    wrist: "Nghiêng ngang",
    pose: "../assets/pose_sample/S.png",
    fingers: ["out", "curl", "fist", "fist", "fist"],
    cue: "Dáng mỏ vịt VSL: ngón trỏ uốn cong chạm đầu ngón cái duỗi ngang.",
    steps: [
      "Nắm chặt 3 ngón (giữa, áp út, út) vào lòng bàn tay, xoay tay hơi nghiêng.",
      "Duỗi ngón cái sang ngang làm cạnh dưới.",
      "Uốn cong ngón trỏ phía trên sao cho đầu ngón trỏ chạm đầu ngón cái như mỏ vịt.",
    ],
  },
  M: {
    group: "Chúc xuống",
    wrist: "Chúc xuống",
    pose: "../assets/pose_sample/M.png",
    fingers: ["fist", "up", "up", "up", "fist"],
    cue: "Cổ tay ở trên, 3 ngón (trỏ, giữa, áp út) duỗi thẳng khép sát chúc xuống.",
    steps: [
      "Lật cổ tay lên trên sao cho bàn tay hướng chúc thẳng xuống dưới.",
      "Gập ngón út và ngón cái gọn phía sau lòng bàn tay.",
      "Duỗi thẳng và khép sát 3 ngón (trỏ, giữa, áp út) chúc xuống (tượng trưng 3 chân chữ m).",
    ],
  },
  N: {
    group: "Chúc xuống",
    wrist: "Chúc xuống",
    pose: "../assets/pose_sample/N.png",
    fingers: ["fist", "up", "up", "fist", "fist"],
    cue: "Giống chữ M nhưng chỉ duỗi 2 ngón (trỏ, giữa) chúc thẳng xuống dưới.",
    steps: [
      "Lật cổ tay lên trên cho bàn tay chúc thẳng xuống dưới.",
      "Gập gọn ngón áp út, ngón út và ngón cái vào trong.",
      "Chỉ duỗi thẳng khép sát 2 ngón (trỏ, giữa) chúc xuống (tượng trưng 2 chân chữ n).",
    ],
  },
  P: {
    group: "Chúc xuống",
    wrist: "Chúc xuống",
    pose: "../assets/pose_sample/P.png",
    fingers: ["touch", "out", "up", "fist", "fist"],
    cue: "Dáng chữ K lật ngược xuống: trỏ chỉ xiên xuống, giữa chúc thẳng xuống.",
    steps: [
      "Tạo dáng chữ K trước rồi gập xoay cổ tay chúc xuống dưới.",
      "Ngón trỏ chỉ xiên ngang xuống, ngón giữa hướng thẳng xuống dưới.",
      "Giữ ngón cái tựa ở giữa hai ngón, 2 ngón còn lại nắm gọn.",
    ],
  },
  Q: {
    group: "Chúc xuống",
    wrist: "Chúc xuống",
    pose: "../assets/pose_sample/Q.png",
    fingers: ["curl", "curl", "fist", "fist", "fist"],
    cue: "Chữ C nhỏ chúc xuống: ngón trỏ và ngón cái uốn cong đối mặt nhau hướng xuống.",
    steps: [
      "Xoay cổ tay chúc bàn tay hướng xuống dưới.",
      "Nắm gọn 3 ngón (giữa, áp út, út) vào lòng bàn tay.",
      "Cong ngón trỏ và ngón cái hướng xuống đối diện nhau, chừa khoảng hở ở giữa.",
    ],
  },
  X: {
    group: "Nâng cao",
    wrist: "Nghiêng 3/4",
    pose: "../assets/pose_sample/X.png",
    fingers: ["fist", "hook", "fist", "fist", "fist"],
    cue: "Gập móc đốt ngón trỏ như lưỡi câu, xoay nhẹ tay góc 3/4 để camera thấy rõ độ móc.",
    steps: [
      "Nắm chặt 3 ngón (giữa, áp út, út) và đặt ngón cái tựa gọn phía trước.",
      "Đưa ngón trỏ lên rồi gập cong 2 đốt đầu tạo hình móc lưỡi câu rõ ràng.",
      "Xoay nhẹ cổ tay góc 3/4 để camera nhìn thấy rõ độ cong móc (tránh bị che khuất).",
    ],
  },
};

/**
 * Mỗi bài học có 3 phần tách biệt rõ ràng:
 *  - newLetters     : Các chữ cái mới được hướng dẫn chi tiết trước khi luyện (Giai đoạn 1)
 *  - practiceTokens : Chuỗi gõ luyện tập có gợi ý hình & 5 ngón (Giai đoạn 2)
 *  - examTokens     : Đề bài kiểm tra KHÁC bài luyện tập, ẩn gợi ý (Giai đoạn 3)
 *  - examTimeSec    : Thời gian đếm ngược hợp lý (~3.4–4.0 giây/ký hiệu)
 */
export const CURRICULUM = [
  {
    stage: 1,
    code: "CHẶNG 01",
    title: "Khởi động bàn tay",
    subtitle: "7 chữ cái trực quan nhất (A, B, C, O, L, I, Y) — cổ tay thẳng, làm quen phản xạ",
    lessons: [
      {
        id: "s1-l1",
        num: "01",
        title: "Nắm & Mở: A – B",
        goal: "Học hai dáng tay đối lập dễ nhất: nắm đấm gọn (A) và bàn tay phẳng khép kín (B).",
        newLetters: ["A", "B"],
        practiceTokens: ["AA", "BB", "AB", "BA", "AAB", "BBA"],
        examTokens: ["BA", "AB", "BB", "AA", "BAB"],
        examTimeSec: 45,
        blindMode: false,
      },
      {
        id: "s1-l2",
        num: "02",
        title: "Vòng cung & Vòng tròn: C – O",
        goal: "Phân biệt vòng cung mở (C) và vòng tròn khép kín (O), kết hợp ôn lại A – B.",
        newLetters: ["C", "O"],
        practiceTokens: ["CC", "OO", "CO", "OC", "CA", "BO", "CAO"],
        examTokens: ["BA", "CO", "BO", "CA", "OC", "COB"],
        examTimeSec: 50,
        blindMode: false,
      },
      {
        id: "s1-l3",
        num: "03",
        title: "Ngón tay tách biệt: L – I – Y",
        goal: "Dựng rõ từng ngón đơn (L, I, Y) và bắt đầu ghép các từ tiếng Việt 2–3 chữ.",
        newLetters: ["L", "I", "Y"],
        practiceTokens: ["LL", "II", "YY", "LA", "LY", "LI", "BI", "CAI"],
        examTokens: ["BA", "CO", "LY", "LO", "LAY", "BAY", "COI"],
        examTimeSec: 60,
        blindMode: false,
      },
    ],
  },
  {
    stage: 2,
    code: "CHẶNG 02",
    title: "Kiểm soát ngón tay",
    subtitle: "7 chữ cái (D, E, U, V, H, K, T) — rèn độ khép sát, góc chữ V và chạm vòng tròn",
    lessons: [
      {
        id: "s2-l4",
        num: "04",
        title: "Trỏ thẳng & Vuốt gập: D – E",
        goal: "Giữ ngón trỏ dựng thẳng cho D và gập đều 4 ngón vuốt cho E.",
        newLetters: ["D", "E"],
        practiceTokens: ["DD", "EE", "DE", "BE", "DA", "LE", "DAY"],
        examTokens: ["BA", "DE", "DO", "BE", "DEO", "DAI", "COE"],
        examTimeSec: 60,
        blindMode: false,
      },
      {
        id: "s2-l5",
        num: "05",
        title: "Khép & Mở hai ngón: U – V",
        goal: "Kiểm soát độ ép khít (U) so với góc tách rộng hình chữ V (V).",
        newLetters: ["U", "V"],
        practiceTokens: ["UU", "VV", "UV", "VU", "DU", "LU", "VUI"],
        examTokens: ["VAY", "DAU", "CU", "VU", "VUI", "LUU"],
        examTimeSec: 55,
        blindMode: false,
      },
      {
        id: "s2-l6",
        num: "06",
        title: "Góc nghiêng & Dấu OK: H – K – T",
        goal: "Phân biệt H, K và dáng OK của chữ T (đặc trưng VSL), ghép từ hoàn chỉnh.",
        newLetters: ["H", "K", "T"],
        practiceTokens: ["HH", "KK", "TT", "HA", "KE", "TA", "HOC", "TOT"],
        examTokens: ["KHOE", "HAY", "TOI", "HAT", "KET", "TUOI"],
        examTimeSec: 70,
        blindMode: false,
      },
    ],
  },
  {
    stage: 3,
    code: "CHẶNG 03",
    title: "Xoay trục cổ tay VSL",
    subtitle: "7 chữ cái (G, R, S, M, N, P, Q) — xoay ngang 90° và lật chúc xuống 180°",
    lessons: [
      {
        id: "s3-l7",
        num: "07",
        title: "Nhóm chỉ ngang: G – R – S",
        goal: "Xoay cổ tay ngang cho G, R và làm dáng mỏ vịt S chuẩn VSL.",
        newLetters: ["G", "R", "S"],
        practiceTokens: ["GG", "RR", "SS", "GA", "RA", "SA", "SAO", "GAO"],
        examTokens: ["ROI", "SACH", "GOI", "RAU", "SOI", "GHE"],
        examTimeSec: 65,
        blindMode: false,
      },
      {
        id: "s3-l8",
        num: "08",
        title: "Nhóm chúc xuống: M – N",
        goal: "Lật cổ tay chúc xuống, phân biệt chính xác 3 ngón (M) và 2 ngón (N).",
        newLetters: ["M", "N"],
        practiceTokens: ["MM", "NN", "ME", "NA", "MN", "NAM", "NHA"],
        examTokens: ["MAN", "MUA", "NANG", "MEN", "NOI", "NAM"],
        examTimeSec: 65,
        blindMode: false,
      },
      {
        id: "s3-l9",
        num: "09",
        title: "Lật ngược xuống: P – Q",
        goal: "Chuyển dáng K úp thành P và C úp thành Q, ghép từ có phụ âm P/Q.",
        newLetters: ["P", "Q"],
        practiceTokens: ["PP", "QQ", "PA", "QUA", "QUE", "PHO", "PIN"],
        examTokens: ["QUEN", "PHIM", "QUAN", "PHU", "QUA", "PAPA"],
        examTimeSec: 70,
        blindMode: false,
      },
    ],
  },
  {
    stage: 4,
    code: "CHẶNG 04",
    title: "Chinh phục 22 chữ & Thực chiến",
    subtitle: "Hoàn thiện chữ X (ngón móc khó nhất), đánh vần câu giao tiếp và tổng kiểm tra 22 chữ",
    lessons: [
      {
        id: "s4-l10",
        num: "10",
        title: "Ngón móc X & Cặp dễ nhầm",
        goal: "Làm chủ chữ X ở góc nghiêng 3/4 và phân biệt rõ X ↔ D ↔ A ↔ S.",
        newLetters: ["X"],
        practiceTokens: ["XX", "XA", "XE", "XD", "XS", "XIN", "XAO", "XANH"],
        examTokens: ["XEM", "XONG", "XUA", "DA", "SA", "XIN", "XAY"],
        examTimeSec: 70,
        blindMode: false,
      },
      {
        id: "s4-l11",
        num: "11",
        title: "Đánh vần câu giao tiếp Việt",
        goal: "Luyện ghép liên tục các cụm từ giao tiếp ngắn, sau đó thi với câu giao tiếp mới.",
        newLetters: [],
        practiceTokens: ["XIN", "CHAO", "BAN", "TOI", "HOC", "KY", "HIEU"],
        examTokens: ["CAM", "ON", "RAT", "NHIEU", "VIET", "NAM"],
        examTimeSec: 75,
        blindMode: false,
      },
      {
        id: "s4-l12",
        num: "12",
        title: "Tổng kiểm tra 22 chữ cái VSL",
        goal: "Luyện tổng hợp bảng chữ cái rồi vượt qua bài kiểm tra mù đủ 22 chữ cái trong 85 giây!",
        newLetters: [],
        practiceTokens: ["ABCD", "EGHI", "KLMN", "OPQR", "STUV", "XY"],
        examTokens: ["YXV", "UTS", "RQP", "ONM", "LKI", "HGE", "DCBA"],
        examTimeSec: 85,
        blindMode: true,
      },
    ],
  },
];

/**
 * Chuyển chuỗi tiếng Việt bất kỳ thành mảng từ (tokens) hợp lệ thuộc 22 chữ VSL.
 */
export function textToVslTokens(rawText) {
  const normalized = rawText
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/đ/g, "d")
    .replace(/Đ/g, "D")
    .toUpperCase();

  const allowed = new Set(VSL_LETTERS);
  return normalized
    .trim()
    .split(/\s+/)
    .map((word) => [...word].filter((ch) => allowed.has(ch)).join(""))
    .filter(Boolean);
}
