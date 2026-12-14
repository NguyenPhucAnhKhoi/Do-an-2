/**
 * SIGNTYPE — Giáo trình Ngôn ngữ Ký hiệu Tiếng Việt (VSL 22 chữ cái không dấu)
 * Cấu trúc 4 Chặng — 12 Bài học thiết kế bám sát bộ ký hiệu VSL mới (22 ảnh mẫu chuẩn):
 *   Chặng 01: Khởi động bàn tay (A–B, C–O, L–I–Y)
 *   Chặng 02: Hình ngón & Bộ hai ngón (D–E, U–V, K–R)
 *   Chặng 03: Chạm ngón & Xoay trục cổ tay (S–T–H, G–P, M–N–Q)
 *   Chặng 04: Chinh phục 22 chữ & Thực chiến (X & cặp dễ nhầm, Giao tiếp, Tổng kiểm tra 22 chữ)
 */

export const VSL_LETTERS = [
  "A", "B", "C", "D", "E", "G", "H", "I", "K", "L",
  "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "X", "Y",
];

/**
 * Trạng thái 5 ngón tay: [Cái, Trỏ, Giữa, Áp út, Út]
 * Giá trị: "up" | "out" | "curl" | "hook" | "touch" | "cross" | "wedge" | "fist"
 */
export const FINGER_NAMES = ["Cái", "Trỏ", "Giữa", "Áp út", "Út"];

export const FINGER_STATE_LABELS = {
  up: "Thẳng",
  out: "Duỗi mở",
  curl: "Uốn cong",
  hook: "Gập móc",
  touch: "Khép chạm",
  cross: "Bắt chéo",
  wedge: "Chêm giữa",
  fist: "Nắm gọn",
};

export const LETTER_INFO = {
  // ==================== CHẶNG 01: KHỞI ĐỘNG BÀN TAY ====================
  A: {
    group: "Cơ bản",
    wrist: "Thẳng đứng",
    pose: "../assets/example/A.png",
    fingers: ["up", "fist", "fist", "fist", "fist"],
    cue: "Nắm chặt 4 ngón vào lòng bàn tay, ngón cái dựng thẳng áp sát cạnh ngoài ngón trỏ.",
    steps: [
      "Giữ cổ tay thẳng đứng, hướng lòng bàn tay thẳng về phía camera.",
      "Cuộn chặt 4 ngón (trỏ, giữa, áp út, út) gọn vào lòng bàn tay.",
      "Duỗi thẳng ngón cái và ép sát bên cạnh ngoài của ngón trỏ, hướng lên trên.",
    ],
  },
  B: {
    group: "Cơ bản",
    wrist: "Thẳng đứng",
    pose: "../assets/example/B.png",
    fingers: ["fist", "up", "up", "up", "up"],
    cue: "4 ngón duỗi thẳng khép kín vào nhau, ngón cái gập ngang sát lòng bàn tay.",
    steps: [
      "Mở thẳng bàn tay, hướng lòng bàn tay thẳng về phía camera.",
      "Ép khít 4 ngón (trỏ, giữa, áp út, út) sát vào nhau, không để hở khe.",
      "Gập ngón cái nằm ngang áp sát vào phần dưới lòng bàn tay.",
    ],
  },
  C: {
    group: "Cơ bản",
    wrist: "Nghiêng 3/4",
    pose: "../assets/example/C.png",
    fingers: ["curl", "curl", "curl", "curl", "curl"],
    cue: "Xoay nhẹ góc 3/4, uốn cong đều 5 ngón tạo hình chữ C mở rõ khoảng trống ở giữa.",
    steps: [
      "Xoay nhẹ cổ tay góc 3/4 sao cho camera nhìn rõ mặt nghiêng của bàn tay.",
      "Khép 4 ngón (trỏ, giữa, áp út, út) lại và uốn cong đều thành vòng cung phía trên.",
      "Uốn cong ngón cái phía dưới đối diện 4 ngón, giữ khoảng trống mở rõ hình chữ C.",
    ],
  },
  O: {
    group: "Cơ bản",
    wrist: "Nghiêng 3/4",
    pose: "../assets/example/O.png",
    fingers: ["touch", "touch", "touch", "touch", "touch"],
    cue: "Xoay nghiêng 3/4, khép kín 4 đầu ngón chạm đầu ngón cái tạo vòng tròn O rõ nét.",
    steps: [
      "Bắt đầu từ dáng chữ C nghiêng góc 3/4 về phía camera.",
      "Uốn sâu thêm cả 4 ngón trên xuống chạm khít vào đầu ngón cái.",
      "Giữ ngón cái cong tròn đối xứng để tạo vòng tròn O kín (khác chữ S có ngón cái duỗi thẳng).",
    ],
  },
  L: {
    group: "Ngón đơn",
    wrist: "Thẳng đứng",
    pose: "../assets/example/L.png",
    fingers: ["out", "up", "fist", "fist", "fist"],
    cue: "Ngón trỏ dựng thẳng lên + ngón cái duỗi ngang tạo góc vuông 90°.",
    steps: [
      "Hướng lòng bàn tay thẳng về camera, giữ cổ tay thẳng đứng.",
      "Nắm chặt 3 ngón (giữa, áp út, út) gọn vào lòng bàn tay.",
      "Dựng thẳng ngón trỏ lên trên và duỗi căng ngón cái sang ngang tạo góc 90°.",
    ],
  },
  I: {
    group: "Ngón đơn",
    wrist: "Thẳng đứng",
    pose: "../assets/example/I.png",
    fingers: ["fist", "fist", "fist", "fist", "up"],
    cue: "Chỉ dựng thẳng duy nhất ngón út, 3 ngón còn lại nắm gọn và ngón cái giữ phía trước.",
    steps: [
      "Hướng lòng bàn tay thẳng về camera, nắm chặt 3 ngón (trỏ, giữa, áp út).",
      "Gập ngón cái ngang phía trước để giữ gọn 3 ngón đang nắm.",
      "Chỉ dựng thẳng duy nhất ngón út hướng lên trên.",
    ],
  },
  Y: {
    group: "Ngón đơn",
    wrist: "Thẳng đứng",
    pose: "../assets/example/Y.png",
    fingers: ["out", "fist", "fist", "fist", "out"],
    cue: "Duỗi mở ngón cái và ngón út sang hai bên (dáng Shaka), 3 ngón giữa nắm chặt.",
    steps: [
      "Nắm chặt 3 ngón ở giữa (trỏ, giữa, áp út) gọn vào lòng bàn tay.",
      "Duỗi rộng ngón cái và ngón út hướng ra hai bên đối xứng.",
      "Giữ lòng bàn tay hướng thẳng về camera để lộ rõ dáng chữ Y.",
    ],
  },

  // ==================== CHẶNG 02: HÌNH NGÓN & BỘ HAI NGÓN ====================
  D: {
    group: "Hình khối",
    wrist: "Nghiêng 3/4",
    pose: "../assets/example/D.png",
    fingers: ["touch", "up", "touch", "touch", "touch"],
    cue: "Xoay nghiêng cạnh tay: ngón trỏ dựng thật thẳng, 3 ngón còn lại gập ngang chạm đầu ngón cái bên dưới.",
    steps: [
      "Giữ cổ tay dựng thẳng và xoay bàn tay góc 3/4 (lộ cạnh và mu bàn tay về camera).",
      "Dựng thẳng hoàn toàn ngón trỏ hướng thẳng lên trên.",
      "Khép 3 ngón (giữa, áp út, út) gập ngang ra trước, chạm các đầu ngón vào đầu ngón cái bên dưới.",
    ],
  },
  E: {
    group: "Hình khối",
    wrist: "Thẳng đứng",
    pose: "../assets/example/E.png",
    fingers: ["curl", "hook", "hook", "hook", "hook"],
    cue: "4 ngón co gập móc xuống dáng vuốt, ngón cái mở nhẹ cạnh dưới và cong đầu vào lòng tay.",
    steps: [
      "Giữ cổ tay thẳng đứng, hướng lòng bàn tay thẳng về phía camera.",
      "Co gập 2 đốt trên của cả 4 ngón (trỏ, giữa, áp út, út) thành dáng móng vuốt hướng xuống.",
      "Mở nhẹ ngón cái sang cạnh ngoài rồi gập cong đốt đầu vào gần lòng bàn tay (để hở giữa lòng tay).",
    ],
  },
  U: {
    group: "Hai ngón",
    wrist: "Thẳng đứng",
    pose: "../assets/example/U.png",
    fingers: ["fist", "up", "up", "fist", "fist"],
    cue: "Ngón trỏ và ngón giữa dựng thẳng ép khít song song nhau (không tách chữ V).",
    steps: [
      "Hướng lòng bàn tay thẳng camera, nắm gọn ngón áp út và ngón út, dùng ngón cái giữ ngang phía trước.",
      "Dựng thẳng cả ngón trỏ và ngón giữa hướng lên trên.",
      "Ép hai ngón khít sát song song vào nhau để phân biệt rõ với chữ V và R.",
    ],
  },
  V: {
    group: "Hai ngón",
    wrist: "Thẳng đứng",
    pose: "../assets/example/V.png",
    fingers: ["fist", "out", "out", "fist", "fist"],
    cue: "Ngón trỏ và ngón giữa dựng thẳng tách rộng rõ hình chữ V, ngón cái giữ 2 ngón dưới.",
    steps: [
      "Nắm gọn ngón áp út và ngón út vào lòng bàn tay, dùng ngón cái giữ ngang phía trước.",
      "Dựng thẳng ngón trỏ và ngón giữa hướng lên trên.",
      "Tách rộng hai ngón tạo góc chữ V rõ ràng, lòng bàn tay hướng thẳng về camera.",
    ],
  },
  K: {
    group: "Hai ngón",
    wrist: "Thẳng đứng",
    pose: "../assets/example/K.png",
    fingers: ["wedge", "out", "out", "fist", "fist"],
    cue: "Giống chữ V (trỏ và giữa mở rộng), nhưng dựng ngón cái chêm thẳng lên vào khe giữa hai ngón.",
    steps: [
      "Hướng lòng bàn tay thẳng camera, nắm gọn ngón áp út và ngón út vào lòng bàn tay.",
      "Dựng thẳng và tách mở ngón trỏ cùng ngón giữa tạo góc chữ V rõ nét.",
      "Dựng ngón cái áp lên trước và chêm đầu ngón cái thẳng vào giữa khe hai ngón trỏ – giữa.",
    ],
  },
  R: {
    group: "Hai ngón",
    wrist: "Thẳng đứng",
    pose: "../assets/example/R.png",
    fingers: ["fist", "cross", "cross", "fist", "fist"],
    cue: "Ngón trỏ và ngón giữa dựng thẳng rồi bắt chéo lên nhau, 2 ngón còn lại nắm gọn có ngón cái giữ.",
    steps: [
      "Hướng lòng bàn tay thẳng camera, nắm gọn ngón áp út và ngón út, đặt ngón cái giữ phía trước.",
      "Dựng thẳng ngón trỏ và ngón giữa lên trên như dáng chữ U.",
      "Vắt chéo ngón trỏ và ngón giữa lên nhau rõ ràng ở phần đốt trên.",
    ],
  },

  // ==================== CHẶNG 03: CHẠM NGÓN & XOAY TRỤC CỔ TAY ====================
  S: {
    group: "Chạm ngón",
    wrist: "Nghiêng 3/4",
    pose: "../assets/example/S.png",
    fingers: ["out", "touch", "touch", "touch", "touch"],
    cue: "Dáng mỏ vịt: ngón cái duỗi thẳng chìa ngang ra, 4 ngón khép cong tựa đầu lên mặt trên ngón cái.",
    steps: [
      "Giữ cổ tay thẳng đứng và xoay nhẹ bàn tay góc 3/4 để camera thấy rõ dáng mỏ vịt.",
      "Duỗi thẳng ngón cái chìa ngang sang một bên (không cong tròn như chữ O).",
      "Khép cả 4 ngón (trỏ, giữa, áp út, út) uốn cong xuống, đặt các đầu ngón tựa lên mặt trên ngón cái.",
    ],
  },
  T: {
    group: "Chạm ngón",
    wrist: "Thẳng đứng",
    pose: "../assets/example/T.png",
    fingers: ["out", "touch", "up", "up", "up"],
    cue: "Ngón cái duỗi ngang + ngón trỏ cong chạm lên ngón cái; 3 ngón (giữa, áp út, út) dựng thẳng khép sát.",
    steps: [
      "Giữ cổ tay thẳng đứng, xoay nhẹ lòng bàn tay hướng về phía camera.",
      "Duỗi ngón cái sang ngang rồi uốn cong ngón trỏ xuống chạm mặt trên ngón cái (tạo khe nhỏ giống chữ S).",
      "Dựng thẳng và khép nhẹ 3 ngón còn lại (giữa, áp út, út) hướng lên trên.",
    ],
  },
  H: {
    group: "Chạm ngón",
    wrist: "Thẳng đứng",
    pose: "../assets/example/H.png",
    fingers: ["touch", "out", "touch", "up", "out"],
    cue: "Gập ngón giữa xuống chạm đầu ngón cái ở giữa lòng tay; 3 ngón (trỏ, áp út, út) dựng thẳng xòe mở.",
    steps: [
      "Giữ cổ tay thẳng đứng, hướng lòng bàn tay thẳng về phía camera.",
      "Gập ngón giữa xuống vào giữa lòng bàn tay và đưa đầu ngón cái lên chạm khít đầu ngón giữa.",
      "Dựng thẳng và xòe mở rõ 3 ngón còn lại (trỏ, áp út, út) hướng lên trên.",
    ],
  },
  G: {
    group: "Chỉ ngang",
    wrist: "Xoay ngang",
    pose: "../assets/example/G.png",
    fingers: ["up", "out", "fist", "fist", "fist"],
    cue: "Mu bàn tay hướng camera: ngón trỏ chỉ ngang sang bên, ngón cái dựng thẳng lên (dáng chữ L xoay ngang).",
    steps: [
      "Xoay bàn tay sao cho mu bàn tay hướng về camera, nắm chặt 3 ngón (giữa, áp út, út).",
      "Duỗi thẳng ngón trỏ chỉ ngang sang một bên.",
      "Dựng thẳng ngón cái hướng lên trên tạo góc mở với ngón trỏ như dáng chữ L xoay ngang.",
    ],
  },
  P: {
    group: "Chỉ ngang",
    wrist: "Gập ngang 90°",
    pose: "../assets/example/P.png",
    fingers: ["wedge", "out", "out", "fist", "fist"],
    cue: "Dáng chữ K gập cổ tay ngang 90° (mu tay hướng camera): trỏ chỉ ngang, giữa chéo xuống, cái chêm giữa.",
    steps: [
      "Bắt đầu từ dáng chữ K rồi gập cổ tay ngang 90° sang một bên để mu bàn tay hướng về camera.",
      "Duỗi thẳng ngón trỏ chỉ ngang sang bên và ngón giữa chỉ chéo xuống dưới tạo góc chữ V mở ngang.",
      "Giữ ngón cái chêm ở giữa phía sau hai ngón, ngón áp út và ngón út nắm gọn phía dưới.",
    ],
  },
  M: {
    group: "Úp mu tay",
    wrist: "Chúc xuống",
    pose: "../assets/example/M.png",
    fingers: ["fist", "up", "up", "up", "fist"],
    cue: "Mu bàn tay hướng camera, cổ tay chúc thẳng xuống: duỗi thẳng khép sát 3 ngón (trỏ, giữa, áp út).",
    steps: [
      "Gập cổ tay chúc bàn tay thẳng xuống dưới, xoay mu bàn tay hướng về phía camera.",
      "Gập gọn ngón út và ngón cái giấu phía sau lòng bàn tay.",
      "Duỗi thẳng và ép sát 3 ngón (trỏ, giữa, áp út) chúc xuống (tượng trưng 3 chân chữ m).",
    ],
  },
  N: {
    group: "Úp mu tay",
    wrist: "Chúc xuống",
    pose: "../assets/example/N.png",
    fingers: ["fist", "up", "up", "fist", "fist"],
    cue: "Giống chữ M (mu tay hướng camera chúc xuống), nhưng chỉ duỗi thẳng khép sát 2 ngón (trỏ, giữa).",
    steps: [
      "Gập cổ tay chúc bàn tay thẳng xuống dưới, xoay mu bàn tay hướng về phía camera.",
      "Gập gọn ngón áp út, ngón út và ngón cái giấu phía sau lòng bàn tay.",
      "Chỉ duỗi thẳng và ép sát 2 ngón (trỏ, giữa) chúc xuống (tượng trưng 2 chân chữ n).",
    ],
  },
  Q: {
    group: "Úp mu tay",
    wrist: "Chúc xuống",
    pose: "../assets/example/Q.png",
    fingers: ["out", "up", "fist", "fist", "fist"],
    cue: "Mu bàn tay hướng camera chúc xuống: ngón trỏ chỉ thẳng xuống và ngón cái duỗi thẳng chéo sang bên (L ngược).",
    steps: [
      "Hướng cổ tay và mu bàn tay chúc thẳng xuống dưới về phía camera.",
      "Nắm gọn 3 ngón (giữa, áp út, út) vào phía sau lòng bàn tay.",
      "Duỗi thẳng ngón trỏ chỉ thẳng xuống dưới và duỗi thẳng ngón cái mở chéo sang bên như dáng chữ L lật ngược.",
    ],
  },

  // ==================== CHẶNG 04: NÂNG CAO & THỰC CHIẾN ====================
  X: {
    group: "Nâng cao",
    wrist: "Nghiêng 3/4",
    pose: "../assets/example/X.png",
    fingers: ["wedge", "hook", "fist", "fist", "fist"],
    cue: "Xoay nhẹ 3/4, kẹp ngón cái dựng bên trong rồi gập móc ngón trỏ chụp lên đầu ngón cái, 3 ngón kia nắm chặt.",
    steps: [
      "Xoay nhẹ cổ tay góc 3/4, nắm chặt 3 ngón (giữa, áp út, út) vào lòng bàn tay.",
      "Dựng ngón cái kẹp gọn bên trong sát phía trên ngón giữa, để lộ rõ phần đầu ngón cái.",
      "Gập móc 2 đốt đầu của ngón trỏ chụp ôm chặt lên phía trên đầu ngón cái.",
    ],
  },
};

/**
 * Mỗi bài học có 3 phần tách biệt rõ ràng:
 *  - newLetters     : Các chữ cái mới được hướng dẫn chi tiết trước khi luyện (Giai đoạn 1)
 *  - practiceTokens : Chuỗi gõ luyện tập có gợi ý hình & 5 ngón (Giai đoạn 2)
 *  - examTokens     : Đề bài kiểm tra KHÁC bài luyện tập, kiểm tra độ thành thạo thực (Giai đoạn 3)
 *  - examTimeSec    : Thời gian chuẩn tham chiếu ở mức Trung bình (~3.1–3.6 giây/ký hiệu)
 */
export const CURRICULUM = [
  {
    stage: 1,
    code: "CHẶNG 01",
    title: "Khởi động bàn tay",
    subtitle: "7 chữ cái trực quan nhất (A, B, C, O, L, I, Y) — cổ tay thẳng & vòng cung cơ bản, làm quen phản xạ",
    lessons: [
      {
        id: "s1-l1",
        num: "01",
        title: "Nắm & Mở: A – B",
        goal: "Làm quen hai dáng tay đối lập dễ nhất: nắm đấm dựng ngón cái (A) và bàn tay duỗi phẳng khép kín (B).",
        newLetters: ["A", "B"],
        practiceTokens: ["AA", "BB", "AB", "BA", "AAB", "BBA"],
        examTokens: ["BA", "AB", "BB", "AA", "BAB"],
        examTimeSec: 40,
        blindMode: false,
      },
      {
        id: "s1-l2",
        num: "02",
        title: "Vòng cung & Vòng tròn: C – O",
        goal: "Xoay nghiêng 3/4 để phân biệt vòng cung mở (C) và vòng tròn khép kín (O), kết hợp ôn A – B.",
        newLetters: ["C", "O"],
        practiceTokens: ["CC", "OO", "CO", "OC", "CA", "BO", "CAO"],
        examTokens: ["BA", "CO", "BO", "CA", "OC", "BAO", "COC"],
        examTimeSec: 55,
        blindMode: false,
      },
      {
        id: "s1-l3",
        num: "03",
        title: "Ngón đơn tách biệt: L – I – Y",
        goal: "Dựng rõ từng ngón đơn tách biệt (L, I, Y) và bắt đầu ghép các từ tiếng Việt 2–3 chữ.",
        newLetters: ["L", "I", "Y"],
        practiceTokens: ["LL", "II", "YY", "LA", "LY", "LI", "BI", "CAI"],
        examTokens: ["BI", "CO", "LY", "LOI", "LAY", "BAY", "COI"],
        examTimeSec: 60,
        blindMode: false,
      },
    ],
  },
  {
    stage: 2,
    code: "CHẶNG 02",
    title: "Hình ngón & Bộ hai ngón",
    subtitle: "6 chữ cái (D, E, U, V, K, R) — làm chủ dáng trỏ nghiêng, bàn tay vuốt và trọn bộ 4 biến thể hai ngón",
    lessons: [
      {
        id: "s2-l4",
        num: "04",
        title: "Trỏ nghiêng & Vuốt gập: D – E",
        goal: "Xoay nghiêng dựng thẳng ngón trỏ cho D và gập móc 4 ngón dáng vuốt cho E, mở khóa nguyên âm E.",
        newLetters: ["D", "E"],
        practiceTokens: ["DD", "EE", "DE", "BE", "DA", "LE", "DAY", "BEO"],
        examTokens: ["BA", "DE", "DO", "BE", "DEO", "DAI", "LEO"],
        examTimeSec: 55,
        blindMode: false,
      },
      {
        id: "s2-l5",
        num: "05",
        title: "Hai ngón khép & mở: U – V",
        goal: "Kiểm soát hai ngón trỏ – giữa dựng thẳng: ép khít song song (U) so với tách góc chữ V (V).",
        newLetters: ["U", "V"],
        practiceTokens: ["UU", "VV", "UV", "VU", "DU", "LU", "VUI", "DAU"],
        examTokens: ["VAY", "DAU", "CU", "VU", "VUI", "LUU", "VOI"],
        examTimeSec: 60,
        blindMode: false,
      },
      {
        id: "s2-l6",
        num: "06",
        title: "Chêm cái & Bắt chéo: K – R",
        goal: "Hoàn thiện bộ 4 chữ hai ngón thẳng đứng: chêm ngón cái vào khe chữ V (K) và vắt chéo hai ngón (R).",
        newLetters: ["K", "R"],
        practiceTokens: ["KK", "RR", "KR", "RK", "KE", "RA", "KEO", "RAU", "ROI"],
        examTokens: ["KEU", "ROI", "KY", "REO", "KIEU", "RAU", "VUI"],
        examTimeSec: 70,
        blindMode: false,
      },
    ],
  },
  {
    stage: 3,
    code: "CHẶNG 03",
    title: "Chạm ngón & Xoay trục cổ tay",
    subtitle: "8 chữ cái (S, T, H, G, P, M, N, Q) — chạm ngón cái tinh tế, xoay ngang và chúc xuống lộ mu bàn tay",
    lessons: [
      {
        id: "s3-l7",
        num: "07",
        title: "Nhóm chạm ngón cái: S – T – H",
        goal: "Chuyển mượt 3 dáng chạm ngón cái: mỏ vịt 4 ngón (S), trỏ chạm cái dựng 3 ngón (T) và giữa chạm cái (H).",
        newLetters: ["S", "T", "H"],
        practiceTokens: ["SS", "TT", "HH", "ST", "TH", "SAO", "TOT", "HOC", "HAY"],
        examTokens: ["SACH", "KHOE", "TOI", "SAO", "HAT", "SUA", "HIEU"],
        examTimeSec: 75,
        blindMode: false,
      },
      {
        id: "s3-l8",
        num: "08",
        title: "Xoay ngang mu tay: G – P",
        goal: "Lật mu bàn tay hướng camera: chữ L xoay ngang dáng chỉ tay (G) và chữ K gập cổ tay ngang 90° (P).",
        newLetters: ["G", "P"],
        practiceTokens: ["GG", "PP", "GP", "PG", "GA", "PHO", "GAO", "PHA", "GHE"],
        examTokens: ["GOI", "PHO", "GHE", "PHU", "GAP", "GHI", "PHAT"],
        examTimeSec: 70,
        blindMode: false,
      },
      {
        id: "s3-l9",
        num: "09",
        title: "Chúc xuống mu tay: M – N – Q",
        goal: "Gập cổ tay chúc xuống lộ mu bàn tay: 3 ngón khép (M), 2 ngón khép (N) và chữ L lật ngược (Q).",
        newLetters: ["M", "N", "Q"],
        practiceTokens: ["MM", "NN", "QQ", "MN", "NQ", "ME", "NAM", "NHA", "QUA"],
        examTokens: ["QUEN", "MAN", "NANG", "QUA", "MUA", "MON", "QUY"],
        examTimeSec: 75,
        blindMode: false,
      },
    ],
  },
  {
    stage: 4,
    code: "CHẶNG 04",
    title: "Chinh phục 22 chữ & Thực chiến",
    subtitle: "Hoàn thiện chữ X (ngón trỏ móc phủ ngón cái), đánh vần câu giao tiếp và tổng kiểm tra 22 chữ",
    lessons: [
      {
        id: "s4-l10",
        num: "10",
        title: "Ngón móc X & Cặp dễ nhầm",
        goal: "Làm chủ chữ X (ngón trỏ gập móc chụp lên đầu ngón cái) và phân biệt rõ X ↔ A ↔ E, K ↔ V ↔ R, S ↔ O ↔ T.",
        newLetters: ["X"],
        practiceTokens: ["XX", "XA", "XE", "KV", "KR", "ST", "XIN", "XANH"],
        examTokens: ["XEM", "XONG", "XUA", "ROI", "KHOE", "SACH", "XAY"],
        examTimeSec: 75,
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
        examTimeSec: 65,
        blindMode: false,
      },
      {
        id: "s4-l12",
        num: "12",
        title: "Tổng kiểm tra 22 chữ cái VSL",
        goal: "Luyện tổng hợp bảng chữ cái rồi vượt qua bài kiểm tra mù đủ 22 chữ cái theo mức độ bạn chọn!",
        newLetters: [],
        practiceTokens: ["ABCD", "EGHI", "KLMN", "OPQR", "STUV", "XY"],
        examTokens: ["YXV", "UTS", "RQP", "ONM", "LKI", "HGE", "DCBA"],
        examTimeSec: 70,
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
