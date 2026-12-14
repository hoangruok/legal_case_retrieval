# Phân tích lỗi KELLER trên dev16

Dùng score checkpoint bước 80, easy, 483 cặp có nhãn. Nhãn 3 được tính là liên quan khi tính AP và P@5; NDCG dùng cả giá trị nhãn 0–3. Kiên đã đối chiếu và xác nhận điểm từng query.

Xem hai query có NDCG@10 thấp nhất. Đã đối chiếu bốn candidate với file gốc, đọc bản tiếng Trung và diễn giải lại; cần kiểm tra thêm bản dịch và ý kiến chuyên môn trước khi kết luận pháp lý.

## Query 4873

- NDCG@10: `0,5666`; AP: `0,3333`; P@5: `0,2`.
- Trong 30 candidate chỉ có một candidate nhãn 3. Candidate `21140` đứng hạng 3; hai candidate phía trên là `34839` nhãn 1 và `36109` nhãn 2.
- Query nói về một nhóm người đến nhà người khác để đòi giải thích, sau đó có hành vi đập phá tài sản. File gốc `21140` kể việc quản lý khu dân cư chỉ đạo người khác phá cửa và xe do mâu thuẫn với chủ nhà; sub-fact giữ lại các tình tiết chính này. Hai vụ cùng có phá hoại tài sản nhưng bối cảnh khác nhau.
- File gốc `34839` có nhiều vụ việc, trong đó có vụ xô xát do tranh chấp quản lý khu dân cư, làm hỏng cửa kính. Sub-fact có nhắc tình tiết này. Có thể các tình tiết chung góp phần làm candidate này được xếp cao, nhưng chưa đủ bằng chứng kết luận model dựa vào tình tiết nào.
- Trong cache `34839`, sub-fact dưới tội danh phá hoại tài sản lại kể vụ dùng chai đánh người ở quán net. Vụ này có trong file gốc nhưng thuộc chuỗi tình tiết khác; cần lưu ý khả năng sub-fact gắn sai tình tiết với tội danh.
- Vì chỉ có một candidate nhãn 3, AP của query này rất nhạy với vị trí của candidate đó. NDCG vẫn tính mức độ liên quan theo các nhãn còn lại.

## Query 4

- NDCG@10: `0,7528`; AP: `0,1807`; P@5: `0`.
- Năm candidate đầu (`7834`, `13531`, `30158`, `20935`, `16364`) đều mang nhãn 2. Năm candidate nhãn 3 nằm ở hạng `10`, `13`, `14`, `17`, `25`.
- Query kể về một cuộc cãi vã, sau đó bị cáo đánh nạn nhân và nạn nhân tử vong. Sub-fact của các candidate phía trên cũng có tình tiết đánh người dẫn đến tử vong. Đây có thể là các trường hợp khó phân biệt theo tình tiết chung; chưa thể nói vì sao nhãn gốc xếp chúng ở mức khác nhau nếu chưa đối chiếu hồ sơ và hướng dẫn gán nhãn.
- File gốc `7834` kể vụ cãi vã ở KTV, đánh vào mặt khiến nạn nhân ngã và sau đó tử vong; sub-fact giữ lại tình tiết này. File gốc cũng có tranh luận giữa bên công tố và bên bào chữa về tội danh.
- Sub-fact `7834` ghi bị cáo bị xác định phạm tội cố ý gây thương tích và kết luận vụ việc không liên quan tội vô ý làm chết người. Tuy nhiên, trường `pjjg` của file gốc ghi tòa tuyên hai bị cáo phạm tội vô ý làm chết người. Đây là điểm sub-fact không khớp kết quả xét xử. `pjjg` được xem để đối chiếu, chưa xác nhận là đầu vào tạo cache; chưa chứng minh lỗi này làm đổi thứ hạng.
- File gốc `20894` kể sau tranh cãi, nhiều người đánh nạn nhân, người này tử vong; sub-fact giữ các sự kiện chính. Trong file gốc, bên công tố đề nghị truy tố và phần `pjjg` ghi tòa tuyên tội cố ý gây thương tích. Không nên tự suy ra lý do chênh lệch nhãn 2 và 3 chỉ từ tội danh.

## Nguồn và giới hạn

- [Score dev16](../../results/KELLER/dev16_scores_step80.csv), [metadata](../../results/KELLER/metadata_step80.json), [metric từng query](../../results/KELLER/dev16_metrics_step80.csv).
- Query gốc: `query_total.json` của repo tác giả; SHA-256 `09d6902077b54bc9102614be698c9e2ee490b152bc2190fca0f473a94436aa97`.
- Cache query, cache candidate và file nhãn dùng để đọc khớp SHA-256 trong metadata lần xuất score. Chưa kiểm tra token sau cắt của bốn candidate trong note này hay nguồn văn bản tạo cache. Candidate `29664` đã được kiểm tra riêng trong note train.
- File gốc đã đối chiếu theo cặp query/candidate: `4/7834.json`, `4/20894.json`, `4873/34839.json`, `4873/21140.json`. SHA-256 lần lượt: `6454546519bcf2f8fd10714f55e7e0326b8c15757c635fb6c1d22f6e8887c75f`, `bf1f3a45b79666b523cc0e026d2df045152c2945278c36badbc315a17360976f`, `cb9b31df57b6f49d51a8ce62299e16813a54e4483b2eb8dd8dfdf271a4eef7ac`, `8650dac0ea0d716d0d63ada5d639c7e0cb0db809a9dbbce2420d740b13968f0f`.
- Các điểm giống nhau và điểm bất nhất ở trên là quan sát để phân tích tiếp, không chứng minh quan hệ nhân quả. Phân tích trong note này chỉ thuộc dev16; kết quả Test27 được ghi trong [note train](KELLER_ke_hoach_train.md).
