"""Build an editable Vietnamese course report using project evidence."""
from pathlib import Path
import csv, json
from PIL import Image
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DOC=Document()
SEC=DOC.sections[0]
SEC.page_width=Cm(21);SEC.page_height=Cm(29.7)
SEC.top_margin=Cm(2);SEC.bottom_margin=Cm(2)
SEC.left_margin=Cm(3);SEC.right_margin=Cm(2)
SEC.header_distance=Cm(.8);SEC.footer_distance=Cm(.9)
SEC.different_first_page_header_footer=True

for name in ['Normal','Title','Subtitle','Heading 1','Heading 2','Heading 3','Caption']:
    s=DOC.styles[name];s.font.name='Times New Roman';s.font.color.rgb=RGBColor(0,0,0)
    s.element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'Times New Roman')
    s.element.get_or_add_rPr().rFonts.set(qn('w:ascii'),'Times New Roman')
    s.element.get_or_add_rPr().rFonts.set(qn('w:hAnsi'),'Times New Roman')
    for attr in ['asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme']:
        s.element.get_or_add_rPr().rFonts.attrib.pop(qn('w:'+attr),None)
for name in ['TOC 1','TOC 2']:
    s=DOC.styles[name] if name in DOC.styles else DOC.styles.add_style(name,WD_STYLE_TYPE.PARAGRAPH)
    s.font.name='Times New Roman';s.font.size=Pt(11);s.font.color.rgb=RGBColor(0,0,0)
    s.paragraph_format.line_spacing=1;s.paragraph_format.space_after=Pt(2)
normal=DOC.styles['Normal'];normal.font.size=Pt(13)
normal.paragraph_format.line_spacing=1.23
normal.paragraph_format.space_after=Pt(6)
normal.paragraph_format.widow_control=True
for name,size in [('Heading 1',16),('Heading 2',14),('Heading 3',13)]:
    s=DOC.styles[name];s.font.size=Pt(size);s.font.bold=True
    s.paragraph_format.space_before=Pt(13);s.paragraph_format.space_after=Pt(7)
    s.paragraph_format.keep_with_next=True
DOC.styles['Title'].font.size=Pt(24)
DOC.styles['Title'].font.bold=True
DOC.styles['Caption'].font.size=Pt(11)
DOC.styles['Caption'].font.italic=True
DOC.styles['Caption'].paragraph_format.line_spacing=1.05
DOC.styles['Caption'].paragraph_format.space_after=Pt(8)

def para(text='',bold=False):
    p=DOC.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
    p.add_run(text).bold=bold
    return p
def h(text,level=2):return DOC.add_heading(text,level)
def chapter(text):
    p=h(text,1);p.paragraph_format.page_break_before=True
def caption(text):
    p=DOC.add_paragraph(text,'Caption');p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    return p
def picture(file,text,width=15.8):
    p=DOC.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next=True
    p.add_run().add_picture(str(file),width=Cm(width))
    caption(text)
def table(headers,rows,widths=None):
    t=DOC.add_table(rows=1,cols=len(headers));t.alignment=WD_TABLE_ALIGNMENT.CENTER
    t.autofit=False
    if widths is None:widths=[16/len(headers)]*len(headers)
    for col,width in zip(t.columns,widths):col.width=Cm(width)
    for cell,width,text in zip(t.rows[0].cells,widths,headers):cell.width=Cm(width);cell.text=str(text)
    for row in rows:
        cells=t.add_row().cells
        for cell,width,text in zip(cells,widths,row):cell.width=Cm(width);cell.text=str(text)
    pr=t._tbl.tblPr
    borders=OxmlElement('w:tblBorders')
    for edge in ['top','left','bottom','right','insideH','insideV']:
        e=OxmlElement('w:'+edge);e.set(qn('w:val'),'single');e.set(qn('w:sz'),'4');e.set(qn('w:color'),'D9D9D9');borders.append(e)
    pr.append(borders)
    repeat=OxmlElement('w:tblHeader');t.rows[0]._tr.get_or_add_trPr().append(repeat)
    for i,row in enumerate(t.rows):
        trpr=row._tr.get_or_add_trPr();no_split=OxmlElement('w:cantSplit');trpr.append(no_split)
        for cell in row.cells:
            cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            tcpr=cell._tc.get_or_add_tcPr()
            margins=OxmlElement('w:tcMar')
            for edge in ['top','bottom','left','right']:
                e=OxmlElement('w:'+edge);e.set(qn('w:w'),'85');e.set(qn('w:type'),'dxa');margins.append(e)
            tcpr.append(margins)
            shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'D9E5F2' if i==0 else ('F4F6F8' if i%2==0 else 'FFFFFF'));tcpr.append(shade)
            for p in cell.paragraphs:
                p.paragraph_format.line_spacing=1.05;p.paragraph_format.space_after=Pt(2);p.paragraph_format.space_before=Pt(2)
                p.paragraph_format.keep_with_next=(i < len(t.rows)-1)
                for r in p.runs:r.font.name='Times New Roman';r.font.size=Pt(10.5);r.bold=(i==0)
    DOC.add_paragraph().paragraph_format.space_after=Pt(0)
    return t
def code(text):
    p=DOC.add_paragraph();p.paragraph_format.line_spacing=1.0;p.paragraph_format.space_after=Pt(8)
    r=p.add_run(text);r.font.name='Consolas';r.font.size=Pt(9)
    return p
def load(path):return json.loads((ROOT/path).read_text(encoding='utf-8'))

TEST_CONFUSION=json.loads((HERE/'tables/test_confusion.json').read_text(encoding='utf-8'))
TEST_CONFIGS=TEST_CONFUSION['configurations']
def number(value):return f'{value:,}'.replace(',','.')
def percent(value):return f'{value*100:.2f}%'.replace('.',',')

# Page number field and TOC field are updated by Word during QA export.
fp=SEC.footer.paragraphs[0];fp.alignment=WD_ALIGN_PARAGRAPH.CENTER
f=OxmlElement('w:fldSimple');f.set(qn('w:instr'),'PAGE');fp._p.append(f)
DOC.core_properties.title='Phát hiện và theo dõi bóng tennis bằng CNN TrackNetV2 và YOLO11s'
DOC.core_properties.subject='Báo cáo đồ án môn Thị giác máy tính'
DOC.core_properties.author='Nhóm thực hiện đồ án'

p=DOC.add_paragraph('BÁO CÁO ĐỒ ÁN MÔN THỊ GIÁC MÁY TÍNH');p.alignment=WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before=Pt(40);p.runs[0].bold=True;p.runs[0].font.size=Pt(15)
p=DOC.add_paragraph('Phát hiện và theo dõi bóng tennis bằng CNN TrackNetV2 và YOLO11s','Title');p.alignment=WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before=Pt(50);p.paragraph_format.space_after=Pt(30)
p=DOC.add_paragraph('Quy trình dữ liệu  Kiến trúc mạng  Thực nghiệm  Đánh giá','Subtitle');p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.runs[0].font.size=Pt(14)
picture(ROOT/'docs/figures/examples/yolo_test.jpg','Hệ thống minh họa vị trí bóng và quỹ đạo trên video tennis',14.8)
p=DOC.add_paragraph('Tháng 11 năm 2026');p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.space_before=Pt(25)

DOC.add_page_break();h('Tóm tắt',1)
para('Đồ án xây dựng hệ thống phát hiện và theo dõi bóng tennis từ video, đồng thời so sánh ba hướng tiếp cận gồm CNN encoder–decoder tự xây dựng, TrackNetV2 triển khai trong dự án và YOLO11s học chuyển giao. Công việc bao quát toàn bộ chuỗi xử lý: thu thập video, cắt rally, trích frame, gán nhãn CVAT, kiểm tra và chia dữ liệu, tạo nhãn đặc thù cho từng mạng, huấn luyện, phân tích loss, lựa chọn cấu hình trên validation, đánh giá test và xuất video minh họa.')
para('Bộ dữ liệu đang sử dụng gồm 33.133 frame thuộc 138 rally, được chia theo video thành 23.000 frame train, 5.129 frame validation và 5.004 frame test. Một phần 5.000 frame khác được bảo toàn ở tập excluded và không tham gia thí nghiệm. Phép so sánh cuối dùng cùng 4.602 frame validation và 4.673 frame test, với điều kiện phát hiện đúng là tâm bóng cách nhãn không quá 5 pixel trong hệ tọa độ 512 × 288.')
para('Kết quả cấu hình được chọn trên validation cho thấy YOLO11s đạt test tracking F1 75,37%, cao hơn CNN 63,80% và TrackNetV2 55,29%. Pipeline YOLO trước lượt fine-tune chung đạt 80,57% và được giữ làm bản demo mặc định. Fine-tune không cải thiện khả năng tổng quát trên test dù có tăng validation F1. Kết quả này nhấn mạnh vai trò của kiểm soát overfitting, độ đại diện dữ liệu và việc tách biệt lựa chọn mô hình với đánh giá cuối. [N1–N3]')
para('Từ khóa: bóng tennis, heatmap, CNN, TrackNetV2, YOLO11s, học chuyển giao, overfitting, association offline.')
DOC.add_page_break();h('Mục lục',1)
p=DOC.add_paragraph();field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'TOC \\o "1-2" \\h \\z \\u');p._p.append(field)

chapter('1 Tổng quan bài toán và mục tiêu')
h('1.1 Bối cảnh và khó khăn')
para('Bóng tennis có kích thước nhỏ so với toàn cảnh sân, di chuyển nhanh và thường bị nhòe khi máy quay ghi hình. Bóng có thể bị vận động viên, vợt hoặc lưới che khuất; các đường sân, logo và điểm sáng cũng tạo nhiều cấu trúc dễ bị nhầm. Một detector chỉ nhìn từng frame có thể bỏ sót khi bóng mờ, trong khi việc dùng chuỗi ảnh đòi hỏi giữ đúng thứ tự thời gian và xử lý mất quan sát.')
para('Nghiên cứu TrackNet đề xuất sử dụng heatmap và các frame liên tiếp để học dấu hiệu của bóng nhỏ, tốc độ cao. Đồ án kế thừa hướng tiếp cận heatmap và đối chiếu với detector YOLO học chuyển giao. Các chỉ số trong tài liệu gốc không được sử dụng làm kết quả của đồ án vì khác dữ liệu và giao thức đánh giá. [T1]')
h('1.2 Phát biểu đầu vào và đầu ra')
para('Đầu vào của hệ thống là video tennis. Đầu ra chính ở mỗi frame gồm trạng thái có hoặc không có phát hiện, tọa độ tâm bóng và điểm tin cậy; các vị trí được liên kết thành quỹ đạo. Đầu ra ứng dụng gồm video MP4 có overlay, dữ liệu tọa độ từng frame và JSON tổng kết. Annotation được dùng trong huấn luyện và chấm điểm, không phải đầu vào bắt buộc của lệnh demo.')
para('Bài toán được tách thành hai phần để đánh giá: detector sinh ứng viên vị trí bóng và hậu xử lý lựa chọn chuỗi ứng viên nhất quán theo thời gian. Sự cải thiện của pipeline có thể đến từ cả detector và hậu xử lý; vì vậy báo cáo trình bày riêng kết quả raw và kết quả sau tracking.')
h('1.3 Mục tiêu thực hiện')
para('Nhóm đặt ra các mục tiêu: xây dựng dữ liệu có quy tắc nhãn nhất quán; triển khai đúng kiến trúc và tiền xử lý của ba mạng; lưu lịch sử huấn luyện để giải thích quyết định; so sánh trên cùng tập frame và cùng sai số cho phép; tạo demo chạy từ video mới mà không sử dụng tọa độ nhãn. Việc đạt quỹ đạo liên tục trên mọi tình huống là hướng cải thiện, chưa được khẳng định từ các kết quả hiện tại.')
h('1.4 Phạm vi và nguyên tắc so sánh')
para('So sánh trong đồ án là so sánh ba pipeline cụ thể trên bộ dữ liệu đã chia. CNN và TrackNetV2 nhận ba frame RGB 512 × 288; YOLO11s nhận một frame với kích thước suy luận imgsz 1280 và có lợi thế pretrained COCO. Do khác ngân sách đầu vào và khởi tạo, kết quả không chứng minh ưu thế tuyệt đối của một họ kiến trúc trong mọi điều kiện. Hệ thống tracking cuối chạy offline, có sử dụng ngữ cảnh các frame phía sau. [N1–N3]')
picture(HERE/'figures/11_end_to_end.png','Hình 1 Quy trình end-to-end của đồ án')

chapter('2 Cơ sở phương pháp và công nghệ sử dụng')
h('2.1 CNN và biểu diễn heatmap')
para('Lớp tích chập học các bộ lọc cục bộ từ ảnh. Encoder giảm độ phân giải không gian và tăng số kênh để học đặc trưng; decoder khôi phục kích thước ảnh để định vị. Skip connection ghép đặc trưng từ encoder vào decoder, giúp giữ chi tiết vị trí của vật thể nhỏ. Đầu ra heatmap thể hiện điểm số bóng tại từng pixel, sau đó được giải mã thành ứng viên tâm.')
para('Với ba frame RGB liên tiếp, ghép theo chiều kênh thu được X có kích thước 9 × 288 × 512. Hai mạng heatmap xuất ba kênh logits 3 × 288 × 512, tương ứng ba thời điểm. Trong giao thức suy luận chung, lấy kênh thứ ba cho frame hiện tại và dùng cửa sổ nhân quả [t−2, t−1, t]; association sau đó vẫn là offline.')
h('2.2 Học chuyển giao với YOLO11s')
para('YOLO11s là mô hình phát hiện đối tượng một giai đoạn. Backbone trích xuất đặc trưng, neck kết hợp nhiều mức phân giải và head dự đoán bounding box cùng điểm lớp. Nhóm dùng trọng số COCO pretrained rồi fine-tune cho một lớp tennis_ball. Tâm bounding box được chuyển sang hệ tọa độ chung để so sánh với hai mạng heatmap. Cấu trúc YOLO11 có các khối C3k2, SPPF và C2PSA; cấu hình cụ thể của checkpoint được lấy từ log huấn luyện trong dự án. [T2, N8]')
h('2.3 Hàm mất mát và mất cân bằng')
para('Một heatmap 512 × 288 có 147.456 pixel, trong khi đĩa nhãn bán kính 2,5 pixel chỉ chiếm khoảng 20 pixel. Nếu mọi pixel có cùng vai trò, nền có thể lấn át tín hiệu bóng. CNN sử dụng weighted binary cross entropy với pos_weight = 100; TrackNetV2 dùng binary focal loss với γ = 2 và phép lấy trung bình. [N4–N6, T3, T4]')
code('CNN: L = mean(−100 y log p − (1−y) log(1−p))\np = sigmoid(z)\nTrackNet: L = mean(−y(1−p)^2 log p − (1−y)p^2 log(1−p))')
para('Trong mã nguồn, BCE được tính trực tiếp từ logits để tăng ổn định số học. Biểu thức trên mô tả ý nghĩa toán học. Focal loss trong bản triển khai này không thêm hệ số α riêng. YOLO ghi ba thành phần box loss, classification loss và distribution focal loss; cấu hình baseline đặt box = 7,5, cls = 0,5 và dfl = 1,5. Không so sánh trực tiếp trị số loss giữa ba mô hình vì khác định nghĩa và cách tổng hợp.')
h('2.4 Công nghệ và môi trường')
table(['Công nghệ','Vai trò trong đồ án'],[
('Python','Chuẩn bị dữ liệu, huấn luyện, đánh giá và demo'),('yt-dlp và FFmpeg','Tải video theo quy trình thu thập, cắt rally, trích frame và mã hóa MP4'),('CVAT và XML','Gán bounding box bóng, tag trạng thái và xuất annotation'),('PyTorch và CUDA','Xây dựng CNN/TrackNetV2, autograd, optimizer và mixed precision'),('Ultralytics 8.4.218','YOLO11s pretrained COCO, train và inference'),('OpenCV và NumPy','Đọc ảnh, BGR sang RGB, resize, ứng viên và homography'),('Google Colab và Drive','GPU, notebook, lưu checkpoint và khôi phục phiên'),('Pandas và Matplotlib','Tổng hợp log, tạo bảng và biểu đồ'),('Git LFS và unittest','Quản lý trọng số và kiểm tra dữ liệu, scoring, tracking, recovery')],[4.2,11.8])
para('Log lượt fine-tune YOLO ghi Python 3.13.16, PyTorch 2.14.1+cu130, Ultralytics 8.4.218 và Tesla T4 14.913 MiB. Nhật ký CNN ban đầu cũng ghi Google Colab Tesla T4. Đây là thông tin của các lượt đã lưu, không đồng nghĩa mọi phiên trong lịch sử có môi trường hoàn toàn giống nhau. Seed huấn luyện được đặt là 42. [N8, N9]')

chapter('3 Thu thập và chuẩn bị dữ liệu')
h('3.1 Lựa chọn và lưu video nguồn')
para('Quy trình thu thập bắt đầu bằng chọn video tennis có góc quay bao quát sân, chất lượng đủ để xác định bóng và ít chuyển cảnh trong pha bóng. Video được tải bằng yt-dlp, kiểm tra thông tin bằng ffprobe và giữ bản nguồn trước khi xử lý. Độ phân giải và FPS phải đọc từ metadata, không suy ra từ tên file. Quy trình ưu tiên nguồn rõ và chất lượng cao nhưng không mặc định mọi video thực tế đều là 1080p. [N10]')
para('Mỗi nguồn được gán ID video, sau đó mỗi pha bóng liên tục được gán ID rally. Thông tin nên gắn kèm URL hoặc ID nguồn, mốc cắt và thông số video để tái lập. Bộ dữ liệu hiện tại tổ chức theo bốn ID video_001, video_002, video_005 và video_008. Độc lập theo ID video chưa bảo đảm độc lập theo trận đấu nếu các nguồn có nội dung trùng; đây là giới hạn cần xét khi mở rộng dữ liệu.')
h('3.2 Cắt rally và trích frame')
para('Rally được xác định là đoạn chơi liên tục từ cùng góc camera. Điểm bắt đầu cần có ngữ cảnh trước cú đánh; điểm kết thúc nằm trước replay hoặc cảnh đổi góc. Nếu đổi camera giữa pha bóng, tách chuỗi để không cho mạng học sự nối tiếp giả. Nhóm dùng FFmpeg cắt clip và trích ảnh PNG theo đúng thứ tự, tên sáu chữ số từ 000000.png. Không lấy cách frame hoặc xóa ảnh khó rồi đánh lại số, vì như vậy làm sai quan hệ chuyển động.')
para('Ảnh và annotation được giữ theo từng rally. Frame_id phải liên tiếp trong cửa sổ ba ảnh; gặp bước nhảy frame hoặc ranh giới rally thì bắt đầu đoạn mới. Với video có FPS biến thiên, khoảng cách một frame không luôn tương ứng cùng độ dài thời gian. Pipeline hiện sử dụng thứ tự frame, do đó chưa đủ cơ sở để diễn giải vận tốc vật lý chỉ từ chỉ số ảnh.')
code('Video nguồn → clip rally → PNG theo thứ tự\nvideo_001 / ytb_001_r001 / 000000.png, 000001.png, ...')
h('3.3 Gán nhãn trên CVAT')
para('Mỗi frame có tối đa một bounding box ball. Các trạng thái không nhìn thấy rõ được thể hiện bằng tag trên ảnh. Tâm bóng của mẫu có box được tính từ trung điểm hai góc box. Không tự suy ra fully_occluded từ thuộc tính occluded của CVAT và không tự nội suy tâm cho trường hợp không quan sát chắc chắn. [N10, N11]')
table(['Trạng thái','Quy tắc nhãn','Cách sử dụng'],[
('visible','Một box bóng, không cần tag riêng','Mẫu dương; tâm box và heatmap có bóng'),('blurred_visible','Một box bao phần bóng nhòe và tag','Mẫu dương nếu vẫn xác định được vị trí'),('uncertain','Không vẽ tâm đoán; có tag','Không chấm vị trí; loại cửa sổ train có frame này'),('fully_occluded','Không box; xác nhận bị che hoàn toàn','Mẫu âm; heatmap rỗng hoặc TXT YOLO rỗng'),('out_of_frame','Không box; xác nhận ngoài khung hình','Mẫu âm; giữ để học không phát hiện nhầm')],[3.4,6.0,6.6])
para('Frame không có box và cũng không có trạng thái xác nhận được xem là chưa review, không tự gán làm mẫu âm. Các ví dụ khó cần xem frame lân cận để hiểu tình huống nhưng vẫn chỉ đặt tâm ở vị trí quan sát được. Quy tắc này hạn chế đưa tâm phỏng đoán vào nhãn và làm sai kết quả đánh giá.')
picture(ROOT/'docs/figures/data/annotation_example.png','Hình 2 Ví dụ frame có box bóng trong dữ liệu sau gán nhãn')
h('3.4 Kiểm tra và sửa annotation')
para('Sau xuất XML, nhóm kiểm tra sự tương ứng giữa tên ảnh và annotation, số box/tag trên mỗi frame, tọa độ trong ảnh, kích thước ảnh và thứ tự ID. Nhật ký ghi nhận sửa lỗi cấu trúc ở 37 rally và kiểm tra lại 138 rally đang dùng. Các trạng thái uncertain được giữ để loại khỏi định vị thay vì chuyển tất cả thành vị trí có nhãn. ZIP xuất gốc được bảo toàn làm bằng chứng trước sửa. [N11]')
para('Kiểm tra cấu trúc xác nhận dữ liệu có thể đọc đúng và không còn lỗi định dạng trong phạm vi đã kiểm tra. Kết quả này không chứng nhận mọi tâm bóng trong toàn bộ dữ liệu đều chính xác về ngữ nghĩa. Các mẫu nhỏ, nhòe và bị che vẫn cần kiểm tra thủ công khi phân tích lỗi.')
h('3.5 Chia tập dữ liệu theo video')
table(['Tập','Video','Rally','Frame gốc'],[
('Train','video_002 và video_008','100','23.000'),('Validation','video_005','19','5.129'),('Test','video_001','19','5.004'),('Excluded','Phần còn lại video_005','19','5.000'),('Đang dùng','Train + validation + test','138','33.133')],[3,6,3,4])
para('Trong train, video_002 có 12.399 frame thuộc 49 rally; video_008 có 10.601 frame thuộc 51 rally. Tỷ lệ theo frame trong ba tập đang dùng xấp xỉ 69,4% train, 15,5% validation và 15,1% test. Manifest là nguồn quyết định tập nào được đọc; không quét đệ quy toàn bộ data vì có cả excluded. [N12]')
para('Chia theo video được thực hiện trước khi tạo cửa sổ ba frame. Nếu chia ngẫu nhiên từng frame hoặc từng cửa sổ, các mẫu chồng lấn có thể dùng chung ảnh giữa train và validation/test, khiến đánh giá quá lạc quan. Tập test được giữ cố định; mọi ngưỡng, checkpoint và tham số tracking của phép so sánh cuối được chọn bằng validation.')
h('3.6 Thống kê trạng thái và độ lệch phân bố')
counts={}
for r in load('log/data_audit/annotation_repairs/validation.json')['rallies']:
    c=counts.setdefault(r['split'],{})
    for key,value in r['statuses'].items():c[key]=c.get(key,0)+value
table(['Tập','Visible','Blurred','Uncertain','Occluded','Out'],[
    (s,*[f"{counts[k].get(x,0):,}".replace(',','.') for x in ['visible','blurred_visible','uncertain','fully_occluded','out_of_frame']])
    for s,k in [('Train','train'),('Val','val'),('Test','test')]], [2,2.8,2.8,2.8,2.8,2.8])
picture(HERE/'figures/10_data_distribution.png','Hình 3 Phân bố trạng thái và tỷ lệ bóng nhòe sau rà soát annotation')
para('Tỷ lệ blurred_visible trong các frame dương chỉ khoảng 2,76% trên train, nhưng là 42,56% trên validation và 37,90% trên test. Đó là dấu hiệu độ lệch phân bố rõ rệt: dữ liệu train có ít ví dụ bóng nhòe hơn dữ liệu đánh giá. Tuy nhiên đây là phân tích mô tả, chưa đủ để quy toàn bộ mức giảm test cho nhòe; góc máy, kích thước bóng, ánh sáng và chất lượng nhãn cũng có thể tham gia.')
h('3.7 Đầu vào cho CNN và TrackNetV2')
para('Các ảnh được đọc bằng OpenCV, đổi BGR sang RGB, resize INTER_LINEAR về 512 × 288 và chuẩn hóa về [0, 1]. Với ảnh gốc kích thước W × H, tâm được đổi thành x′ = x × 512/W và y′ = y × 288/H. Ba frame được ghép thành 9 kênh. Nhãn cho mỗi frame là đĩa nhị phân bán kính 2,5 pixel quanh tâm, không phải Gaussian heatmap.')
code('Y(u,v) = 1 nếu (u−x′)^2 + (v−y′)^2 ≤ 2,5^2\nY(u,v) = 0 ở các vị trí khác\nX: [B, 9, 288, 512]       Y: [B, 3, 288, 512]')
para('Chuỗi train phải có đủ ba frame liên tiếp trong cùng rally và không chứa uncertain. Theo cấu hình baseline, có 18.400 chuỗi train và 4.319 chuỗi validation hợp lệ. Hai con số này là số mẫu cửa sổ dùng cho loss, không phải số frame của phép chấm điểm chung. Khi suy luận, các frame đầu không đủ ngữ cảnh là warm-up; không nối qua khoảng thiếu ảnh. [N4–N6]')
picture(ROOT/'docs/figures/data/heatmap_example.jpg','Hình 4 Ví dụ vị trí tâm và đĩa heatmap trên ảnh resize 512 × 288',12.5)
h('3.8 Đầu vào cho YOLO')
para('Nhãn YOLO gồm class_id và box chuẩn hóa: xc = (xmin + xmax)/(2W), yc = (ymin + ymax)/(2H), w = (xmax − xmin)/W, h = (ymax − ymin)/H. Chỉ có một lớp bóng. Ảnh và TXT phải cùng tên gốc; thêm tiền tố video/rally để tránh ghi đè khi ghép nhiều rally có cùng tên frame.')
para('Pipeline YOLO dùng trong thực nghiệm cuối giữ frame fully_occluded/out_of_frame như ảnh âm với file nhãn rỗng, và bỏ uncertain. Điều này khác converter YOLO đời đầu chỉ xuất mẫu có box; khi tái lập phải dùng prepare_yolo_dataset.py và chính sách trong audit của lượt train tương ứng. imgsz 1280 là kích thước mục tiêu của Ultralytics với resize/letterbox, không phải kéo giãn mọi ảnh thành hình vuông. [N13]')

chapter('4 Kiến trúc của ba mô hình')
h('4.1 Quy ước đếm lớp ẩn')
para('Để tránh nhập nhằng, với hai mạng heatmap, báo cáo đếm mỗi Conv2d là một lớp tích chập; lớp dự đoán cuối 1 × 1 không được tính vào số lớp tích chập ẩn. BatchNorm, ReLU, pooling, upsample và phép concat được mô tả riêng. Cả hai mạng không có lớp fully connected trong kiến trúc đang dùng. Số lớp của YOLO do Ultralytics công bố theo cây module là một quy ước khác, không được đồng nhất với số lớp Conv2d của hai mạng còn lại.')
table(['Thuộc tính','CNN','TrackNetV2','YOLO11s'],[
('Đầu vào','3 RGB, 9 kênh','3 RGB, 9 kênh','1 RGB, 3 kênh'),('Tích chập ẩn','15 Conv2d','17 Conv2d','Nhiều khối lồng nhau'),('Head đầu ra','1 Conv2d 1 × 1','1 Conv2d 1 × 1','Detect đa tỷ lệ'),('Tổng Conv2d heatmap','16','18','Không dùng cùng cách đếm'),('Tham số','10.149.635','11.334.147','9.428.179 theo log train'),('Khởi tạo','PyTorch mặc định','PyTorch mặc định','COCO pretrained'),('Đầu ra','3 heatmap logits','3 heatmap logits','BBox và confidence')],[4.2,3.9,3.9,4])
h('4.2 CNN encoder decoder có skip connection')
para('CNN dùng ba khối encoder, một bottleneck và ba khối decoder. Mỗi encoder/decoder gồm hai lần Conv 3 × 3 → BatchNorm → ReLU; bottleneck có ba lần. Conv 3 × 3 đặt padding = 1, bias = False. MaxPool 2 × 2 giảm kích thước; upsample nearest tăng gấp đôi và ghép đặc trưng encoder cùng mức. Head Conv 1 × 1 chuyển 64 kênh sang ba logits. [N4]')
table(['Khối','Số Conv','Kênh vào → ra','Đặc trưng đầu ra C × H × W'],[
('Encoder 1','2','9 → 64','64 × 288 × 512'),('Encoder 2','2','64 → 128 sau pool','128 × 144 × 256'),('Encoder 3','2','128 → 256 sau pool','256 × 72 × 128'),('Bottleneck','3','256 → 512 sau pool','512 × 36 × 64'),('Decoder 1','2','512 + 256 → 256','256 × 72 × 128'),('Decoder 2','2','256 + 128 → 128','128 × 144 × 256'),('Decoder 3','2','128 + 64 → 64','64 × 288 × 512'),('Output','1','64 → 3 bằng Conv 1 × 1','3 × 288 × 512')],[3.2,1.8,5.5,5.5])
para('Tổng số tích chập ẩn là 2 + 2 + 2 + 3 + 2 + 2 + 2 = 15, kèm một tích chập đầu ra thành 16. Có 15 BatchNorm và 15 ReLU trong các khối ẩn. Skip connection giúp giữ vị trí chi tiết nhưng năng lực mạng khoảng 10,15 triệu tham số cũng tạo nguy cơ học quá đặc thù dữ liệu khi nguồn video còn ít.')
h('4.3 TrackNetV2 đã huấn luyện trong dự án')
para('Bản TrackNetV2 được chấm và chạy demo là kiến trúc trong model/trained_heatmap_models.py, đã được strict-load với checkpoint. File model/tracknetv2.py là một triển khai khác và không được dùng để suy ra kiến trúc của trọng số đã train. Đồ án gọi tên theo nhánh thực nghiệm trong repo; không mặc định bản này đồng nhất mọi chi tiết với một triển khai TrackNetV2 bên ngoài. [N4, N5]')
table(['Khối','Số Conv','Kênh vào → ra','Đặc trưng đầu ra'],[
('Encoder 1','2','9 → 64','64 × 288 × 512'),('Encoder 2','2','64 → 128','128 × 144 × 256'),('Encoder 3','3','128 → 256','256 × 72 × 128'),('Bottleneck','3','256 → 512','512 × 36 × 64'),('Decoder 1','3','512 + 256 → 256','256 × 72 × 128'),('Decoder 2','2','256 + 128 → 128','128 × 144 × 256'),('Decoder 3','2','128 + 64 → 64','64 × 288 × 512'),('Head','1','64 → 3 bằng Conv 1 × 1','3 × 288 × 512')],[3.2,1.8,5.5,5.5])
para('TrackNetV2 có 17 lớp Conv2d ẩn và một head, tổng 18 Conv2d, cùng 17 ReLU và 17 BatchNorm. Thứ tự khối là Conv → ReLU → BatchNorm, bias = True, khác CNN Conv → BatchNorm → ReLU. Tổng số tham số là 11.334.147. Độ sâu tăng không tự bảo đảm kết quả tốt hơn; cần xét loss, tiền xử lý, dữ liệu và khả năng tổng quát.')
h('4.4 YOLO11s và cách xác định số lớp')
para('Log huấn luyện một lớp ghi YOLO11s có 181 layers, 9.428.179 parameters và 9.428.163 gradients. Đây là tổng theo hàm summary của phiên bản Ultralytics đang dùng, bao gồm các module lồng trong các khối; không nên viết rằng YOLO có 180 lớp ẩn chỉ bằng cách trừ một head. Ở mức cấu hình ngoài cùng có 24 module đánh số 0–23: 23 module trước Detect và một Detect head; trong đó có cả Upsample/Concat, không phải tất cả đều là lớp học được. [N8]')
table(['Phần','Module trong log','Chức năng'],[
('Backbone 0–10','Conv, C3k2, SPPF, C2PSA','Trích xuất và tăng ngữ cảnh, attention'),('Neck 11–22','Upsample, Concat, C3k2, Conv','Kết hợp đặc trưng nhiều độ phân giải'),('Head 23','Detect, đầu vào kênh 128/256/512','Dự đoán box và điểm lớp trên ba mức')],[3.4,6.2,6.4])
para('Các mức đưa vào Detect là module 16, 19 và 22, tương ứng ba tỷ lệ đặc trưng. Đối với bóng nhỏ, độ phân giải đầu vào và đặc trưng đa tỷ lệ là các yếu tố phù hợp để khảo sát. Tuy vậy, đồ án chưa có ablation tách riêng tác động của C2PSA, từng mức head hoặc pretrained; không quy toàn bộ kết quả cho một khối kiến trúc.')

chapter('5 Huấn luyện và phân tích diễn biến loss')
h('5.1 Tổ chức các giai đoạn thực nghiệm')
table(['Lượt thực nghiệm','Khởi đầu','Mốc hoàn tất và cách chọn'],[
('CNN ban đầu','Khởi tạo mới; Adam 1e−4','8 epoch đầy đủ; giữ epoch 5 theo val loss'),('CNN augmentation riêng','Từ CNN epoch 5; LR 5e−5','1 epoch; lưu cả kết quả không cải thiện'),('TrackNetV2 ban đầu','Khởi tạo mới; Adadelta LR 1,0','5 epoch; giữ epoch 4 theo point F1 sau sửa tiền xử lý'),('YOLO baseline','YOLO11s COCO; AdamW 1e−3','Có log 6 epoch; cấu hình ban đầu đặt 20'),('YOLO refinement','Checkpoint point F1 baseline; AdamW 1e−4','4 epoch; chọn refinement epoch 3'),('Fine-tune chung','Các baseline đã kiểm tra','3 epoch mỗi mạng; chọn checkpoint và tracking trên val')],[4.2,5.2,6.6])
para('Không nối số epoch của các lượt khác nhau thành một đường loss liên tục nếu đã đổi LR, augmentation, sampler hoặc cách tính. CNN baseline trong bảng so sánh cuối là bản augmentation một epoch được giữ làm mốc Phase 3, không phải nguyên trạng CNN epoch 5 ban đầu. TrackNet baseline là epoch 4; YOLO baseline là refinement epoch 3. [N1–N3, N7–N9]')
h('5.2 Cấu hình huấn luyện ban đầu')
table(['Thông số','CNN','TrackNetV2','YOLO baseline'],[
('Loss','Weighted BCE, pos_weight 100','Binary focal γ = 2','Box + cls + DFL'),('Optimizer','Adam','Adadelta','AdamW'),('Learning rate','1e−4','1,0; rho 0,95; eps 1e−7','1e−3; cosine schedule'),('Batch size','4','4','16'),('Kích thước','512 × 288, ba RGB','512 × 288, ba RGB','imgsz 1280, rect=True'),('AMP','Có','Có','Có'),('Seed','42','42','42')],[3.3,4.2,4.3,4.2])
para('Một epoch heatmap train duyệt 18.400 cửa sổ hợp lệ. Với batch 4, số batch train ban đầu là 4.600. CNN ban đầu mất khoảng 90–96 phút mỗi epoch trên môi trường ghi nhận, TrackNet khoảng 71–74 phút. Các thời gian này gồm điều kiện đọc dữ liệu của từng lượt; không dùng để kết luận FPS suy luận hoặc so sánh tốc độ công bằng khi khác loader và cache.')
h('5.3 CNN giảm loss trước khi xuất hiện overfitting')
cnn=list(csv.DictReader((ROOT/'log/baselines/cnn_run_01/loss_history.csv').open(encoding='utf-8-sig')))
table(['Epoch','Train loss','Validation loss','Phút'],[(r['epoch'],f"{float(r['train_loss']):.8f}",f"{float(r['val_loss']):.8f}",f"{float(r['seconds'])/60:.1f}") for r in cnn],[2,5,5,4])
picture(HERE/'figures/01_cnn_loss.png','Hình 5 Loss train và validation của CNN qua đủ 8 epoch')
para('Ở epoch 1–5, validation loss giảm từ 0,00663937 xuống 0,00322463, cho thấy mô hình cải thiện trên tập validation theo mục tiêu weighted BCE. Train loss giảm mạnh nhất sau epoch đầu. Từ epoch 2, train loss thấp hơn validation loss; riêng khoảng cách đó chưa đủ kết luận overfitting, vì train và validation khác dữ liệu, chế độ BatchNorm và thời điểm tính trọng số trong epoch.')
h('5.4 Bằng chứng overfitting của CNN ở epoch 6 đến 8')
para('Sau epoch 5, validation loss tăng liên tiếp lên 0,00381583 ở epoch 6, 0,00428707 ở epoch 7 và 0,00455849 ở epoch 8. Cùng thời gian đó, train loss giảm từ 0,00098992 xuống 0,00073559. So với epoch 5, train loss giảm 25,69% nhưng validation loss tăng 41,36%. Xu hướng trái chiều liên tiếp là bằng chứng rõ về dấu hiệu overfitting trong lượt CNN ban đầu. [N7]')
picture(HERE/'figures/02_cnn_gap.png','Hình 6 Khoảng cách validation loss và train loss của CNN tăng ở cuối lượt')
para('Đánh giá checkpoint cũng củng cố nhận xét trên: bảng validation của CNN ban đầu ghi point F1 epoch 5 là 88,72%, trong khi epoch 8 là 84,80%, giảm 3,91 điểm phần trăm. Đây là phép đối chiếu trong lượt đánh giá CNN ban đầu; không thay trực tiếp cho F1 của baseline augmentation trong bảng so sánh chung. [N7]')
h('5.5 Hướng xử lý CNN đã thực hiện và ý nghĩa kết quả')
para('Nhóm giữ checkpoint epoch 5 có validation loss thấp nhất, dừng sớm bằng quyết định thủ công và không chọn epoch cuối chỉ vì train loss thấp. Sau đó thử thêm một epoch từ epoch 5 với learning rate giảm từ 1e−4 xuống 5e−5 và augmentation đồng bộ. Point F1 validation của lượt đó là 87,79%, thấp hơn 88,72% của checkpoint epoch 5 trong bảng đánh giá tương ứng. Kết quả không cải thiện được giữ lại thay vì loại khỏi báo cáo. [N7, N9]')
para('Vì đồng thời thay learning rate và augmentation, thí nghiệm này không tách được hiệu quả riêng của từng biện pháp. Báo cáo không mô tả việc dừng này thành early stopping tự động. Hướng tiếp theo là thêm early stopping theo validation với patience/min_delta, kiểm tra weight decay hoặc giảm độ phức tạp và bổ sung dữ liệu độc lập; đó là đề xuất, chưa phải biện pháp đã được chứng minh hiệu quả trong lượt này.')
h('5.6 TrackNetV2 loss giảm nhưng checkpoint cuối chưa tốt nhất')
track=load('log/baselines/tracknetv2_run_01/history.json')
corrected=load('log/baselines/tracknetv2_run_01/eval_cv2/summary.json')['validation_checkpoint_comparison']
table(['Epoch','Train focal loss','Val focal loss','Val point F1 đã sửa'],[(x['epoch'],f"{x['train_loss']:.8f}",f"{x['val_loss']:.8f}",f"{y['f1_selected']*100:.2f}%") for x,y in zip(track,corrected)],[2,4.7,4.7,4.6])
picture(HERE/'figures/03_tracknet_loss_f1.png','Hình 7 TrackNetV2 có validation loss giảm nhưng point F1 đạt đỉnh ở epoch 4')
para('Train và validation focal loss đều giảm qua năm epoch; không có bằng chứng loss phân kỳ như CNN trong đoạn log này. Tuy nhiên val loss giảm từ 0,00009933 ở epoch 4 xuống 0,00009584 ở epoch 5, trong khi point F1 giảm từ 78,56% xuống 77,51%. Nhóm chọn epoch 4 theo chất lượng định vị validation. Loss được lấy trung bình trên nhiều pixel, còn point F1 phụ thuộc đỉnh heatmap và ngưỡng nên hai tiêu chí có thể chọn khác checkpoint.')
para('Một vấn đề kỹ thuật được phát hiện là sai khác tiền xử lý giữa đường đọc ảnh huấn luyện và đánh giá. Nhóm đối chiếu lại bằng OpenCV INTER_LINEAR phù hợp đường train rồi chấm lại checkpoint. Đây là lý do cần dùng bảng eval_cv2 khi mô tả lựa chọn epoch 4; các bảng validation cũ được giữ để truy nguyên nhưng không trộn số liệu. [N5]')
h('5.7 YOLO baseline và refinement learning rate thấp')
picture(HERE/'figures/04_yolo_losses.png','Hình 8 Ba cặp train và validation loss của YOLO baseline qua 6 epoch có log')
para('YOLO baseline có train classification loss giảm từ 2,53717 xuống 0,77822, nhưng validation classification loss dao động mạnh và đạt 2,83817 ở epoch 6. Box loss validation có xu hướng giảm; DFL thay đổi nhỏ hơn. Vì từng thành phần hành xử khác nhau, không thể kết luận mô hình tốt lên chỉ bằng train loss hoặc một thành phần validation loss. Point F1 validation baseline dao động từ 73,94% ở epoch 1 đến 47,56% ở epoch 4 rồi hồi phục ở epoch 5. [N8]')
picture(HERE/'figures/06_yolo_refinement.png','Hình 9 Refinement YOLO và phần classification loss còn lưu của lượt fine-tune chung')
para('Nhóm dùng checkpoint có point F1 validation tốt để refinement với AdamW LR 1e−4, thấp hơn baseline 10 lần. Point F1 qua bốn epoch refinement lần lượt là 75,76%, 78,39%, 80,95% và 78,63%. Chọn epoch 3 theo point F1, dù box loss validation còn giảm ở epoch 4. Kết quả 80,95% ở đây là detector raw validation; sau association của cùng baseline, validation F1 là 94,27%.')
para('CSV native refinement đang giữ hai epoch đầu, trong khi refinement_history_complete.json có point F1 và native validation metrics đủ bốn epoch. Với lượt fine-tune chung, CSV native giữ loss ở epoch 2 và 3; không tự tạo thêm train/val loss cho epoch 1. Các đường bị thiếu được nêu theo phạm vi nguồn, không nội suy thành kết quả đã đo.')
h('5.8 Biểu đồ tương quan train loss và validation loss')
picture(HERE/'figures/05_loss_correlations.png','Hình 10 Tương quan train và validation loss theo từng epoch với cỡ mẫu được ghi rõ')
para('Biểu đồ scatter gắn nhãn số epoch cho từng điểm. Pearson r toàn lượt lần lượt khoảng 0,865 cho CNN với n = 8, 0,789 cho TrackNetV2 với n = 5 và −0,647 cho classification loss YOLO với n = 6. Hệ số này chỉ mô tả quan hệ trong các mốc huấn luyện có log, không là kiểm định nguyên nhân hoặc bằng chứng tổng quát hóa.')
para('Đặc biệt, r dương của toàn bộ CNN không phủ nhận overfitting cuối lượt: điểm epoch 1 có train loss lớn ảnh hưởng mạnh đến tương quan toàn chuỗi, trong khi đoạn epoch 6–8 thể hiện train giảm và val tăng. Cần đọc scatter cùng learning curve và kết quả định vị. Các điểm epoch cũng không phải mẫu độc lập ngẫu nhiên, nên không suy ra ý nghĩa thống kê từ r với n nhỏ.')
h('5.9 Fine tune chung cho dữ liệu khó')
para('Lượt chung chạy ba epoch mỗi mạng. CNN dùng Adam LR 5e−5, TrackNet dùng Adadelta LR 0,3, batch thực tế của hai mạng heatmap là 8 theo config đã lưu. YOLO dùng AdamW LR 5e−5, batch 16 và imgsz 1280. Các thông số này lấy từ run config thực tế, không chỉ từ giá trị mặc định của script. [N6]')
para('Với heatmap, nhóm áp dụng flip ngang xác suất 0,5, brightness và contrast trong [0,85; 1,15], motion blur xác suất 0,15 với kernel 3. Các phép biến đổi đồng bộ trên ba frame và nhãn để giữ nhất quán thời gian. WeightedRandomSampler tăng trọng số chuỗi chứa bóng nhòe lên 2,5, mục tiêu âm lên 1,5 và chuỗi khác là 1. YOLO bổ sung motion blur xác suất 0,15, JPEG compression xác suất 0,1 với quality 75–100 và scale 0,2.')
picture(HERE/'figures/07_finetune_loss_f1.png','Hình 11 Train loss và validation point F1 của hai mạng heatmap trong fine-tune chung')
para('CNN fine-tune có train loss 0,00125223 → 0,00108669 → 0,00099702; validation raw F1 87,83% → 85,45% → 89,42%. TrackNet có train focal loss giảm 0,00005747 → 0,00005285 → 0,00005072; validation raw F1 79,49% → 80,33% → 79,86%. Các log này lưu validation F1, không lưu validation loss; trục phụ trong Hình 11 là F1 và không được gọi là loss. Quyết định cuối còn xét association theo giao thức chung.')
h('5.10 Xử lý lỗi huấn luyện và khả năng khôi phục')
para('Nhóm kiểm tra cache RGB để bảo đảm tương đương đường tiền xử lý đã chọn. Khi gặp AMP tràn gradient, mã khôi phục bỏ cập nhật không hữu hạn, giảm loss scale một nửa và không đưa gradient sai vào optimizer. Sau bước unscale, gradient hợp lệ được clip norm tối đa 5. Lượt CNN fine-tune epoch 3 ghi một cập nhật AMP bị bỏ qua; TrackNet ghi không có cập nhật bị bỏ qua ở ba epoch hoàn tất. [N6]')
para('Checkpoint lưu model, optimizer, scheduler, GradScaler, history và trạng thái RNG. Nếu runtime ngắt giữa epoch, epoch đó được chạy lại; nếu đã lưu checkpoint nhưng còn pending validation, hệ thống chấm nốt validation trước khi tiếp tục. Đây là cơ chế khôi phục tiến trình, không phải biện pháp tự động chữa overfitting. Các kiểm thử recovery xác minh những nhánh xử lý liên quan trong repo. [N6, N14]')

chapter('6 Giao thức đánh giá và lựa chọn cấu hình')
h('6.1 Tập frame chung và tọa độ chung')
para('Phép so sánh cuối dùng cùng 4.602 frame validation và 4.673 frame test cho mọi mô hình. Một frame được chấm khi có cửa sổ nhân quả ba ID liên tiếp trong cùng rally và target hiện tại không uncertain. Điều kiện này khác việc loại mọi cửa sổ train có uncertain ở bất kỳ frame nào. Nhờ mask chung, YOLO không có thêm lợi thế được chấm trên các target không đủ điều kiện của hai mô hình chuỗi. [N13]')
para('Tọa độ dự đoán và nhãn được đưa về hệ 512 × 288. Điều kiện đúng là khoảng cách Euclid không quá 5 pixel. Trong tập chung, validation có 4.305 frame dương và 297 frame âm; test có 3.999 frame dương và 674 frame âm. Số frame đánh giá nhỏ hơn số ảnh gốc vì loại uncertain và những vị trí không đủ điều kiện cửa sổ.')
h('6.2 Định nghĩa TP FP FN TN và các chỉ số định vị')
table(['Tình huống','Đóng góp vào chỉ số'],[
('Có bóng, phát hiện cách tâm nhãn ≤ 5 pixel','TP tăng 1'),('Có bóng, không phát hiện','FN tăng 1'),('Có bóng, phát hiện sai vị trí > 5 pixel','FP tăng 1 và FN tăng 1'),('Frame âm, phát hiện bóng','FP tăng 1'),('Frame âm, không phát hiện','TN tăng 1'),('Target uncertain','Không đưa vào tập chấm')],[10.5,5.5])
code('Precision = TP / (TP + FP)\nRecall    = TP / (TP + FN)\nF1        = 2TP / (2TP + FP + FN)')
para('Sai vị trí ở frame có bóng vừa bỏ lỡ bóng thật vừa sinh một phát hiện sai, nên được tính cả FP lẫn FN. Do đó TP + FP + FN + TN có thể lớn hơn số frame; không diễn giải bảng như confusion matrix phân loại nhị phân thông thường. F1 được tính từ tổng số đếm trên toàn tập, không phải trung bình F1 từng rally. Không dùng accuracy hoặc mAP bounding box để thay cho point F1 trong so sánh chính. [N13]')
h('6.3 Ma trận nhầm lẫn về sự hiện diện và phân tích lỗi định vị')
para('Để có ma trận nhầm lẫn 2 × 2 đúng nghĩa, nhóm đánh giá riêng sự hiện diện: nhãn dương là visible hoặc blurred_visible; nhãn âm là fully_occluded hoặc out_of_frame. “Có phát hiện” nghĩa là pipeline đã xuất một điểm bóng hợp lệ sau ngưỡng và hậu xử lý đã đóng băng. Trong phép đánh giá sự hiện diện, một điểm trên frame dương vẫn được tính là phát hiện dương dù lệch quá 5 pixel; độ chính xác vị trí được phân tích riêng. Nhãn âm ở đây biểu thị không có điểm bóng quan sát được theo quy ước gán nhãn, kể cả trường hợp bóng bị che hoàn toàn.')
para('Gọi C là số frame dương định vị đúng, L là số frame dương có điểm sai vị trí, M là số frame dương không có phát hiện, A là số frame âm có phát hiện và T là số frame âm không có phát hiện. Năm nhóm này loại trừ nhau và bao phủ toàn bộ tập chấm. Ma trận có hàng là nhãn thực tế, cột là dự đoán, cùng thứ tự dương rồi âm.')
code('Ma tran hien dien = [[C + L, M], [A, T]]\nTP_dinh_vi = C;  FP_dinh_vi = L + A\nFN_dinh_vi = L + M;  TN = T\nC + L + M = 3999;  A + T = 674\nC + L + M + A + T = 4673  (test)')
para('Mỗi ô của ma trận trình bày số frame và tỷ lệ phần trăm theo hàng. Mỗi frame được tính đúng một lần nên tổng bốn ô bằng 4.673. Các ma trận này bổ sung khả năng giải thích lỗi; thứ hạng mô hình vẫn dựa trên point F1 với bán kính 5 pixel ở mục 6.2. Các kết quả được đếm lại từ dự đoán test đã lưu và đối chiếu với TP, FP, FN, TN cùng Precision, Recall, F1 gốc; không chọn lại ngưỡng hoặc checkpoint bằng test. [N16]')
h('6.4 Chọn ngưỡng và hậu xử lý trên validation')
para('Trước hết quét confidence trên validation để chọn ngưỡng detector theo point F1. Sau đó đánh giá các ứng viên hậu xử lý với đặc trưng chuyển động, gia tốc, độ phù hợp màu và trạng thái mất dấu. Hàm chọn quỹ đạo hoạt động trên ứng viên detector; tọa độ nhãn và trạng thái visibility không được dùng để tạo quỹ đạo. [N3, N13]')
para('So với baseline cùng mô hình, một cấu hình mới chỉ được chọn khi validation F1 tăng ít nhất 0,002, tức 0,2 điểm phần trăm, và recall validation không thấp hơn baseline. Trong các cấu hình đủ điều kiện, lấy F1 lớn nhất; nếu không có thì giữ baseline. Checkpoint, ngưỡng và tracking sau đó được đóng băng trong frozen_selection.json trước khi chấm test. Không điều chỉnh lại bằng test. [N3]')
table(['Mô hình','Checkpoint được chọn','Phương pháp cuối','Ngưỡng raw'],[
('CNN','Fine-tune chung epoch 3','Raw, không association','0,988668'),('TrackNetV2','Baseline epoch 4','Temporal association','0,536859'),('YOLO11s','Fine-tune chung epoch 2','Temporal association','0,040833'),('YOLO baseline đối chiếu','Refinement epoch 3','Temporal association','0,021942')],[3.1,5.0,4.7,3.2])
para('CNN được chọn có method = raw nên kết quả sau bước lựa chọn tracking trùng detector raw; không mô tả là association luôn cải thiện mọi checkpoint. Ngưỡng raw trong bảng khác min_conf dùng để chấm ứng viên quỹ đạo. Các cấu hình cuối đều max_gap = 0 vì nội suy chưa đạt điều kiện chọn trên validation; không nhận các điểm nội suy như phát hiện thật để nâng kết quả.')
h('6.5 Giới hạn của phép so sánh')
para('Giao thức chung làm thống nhất đối tượng chấm và định nghĩa đúng/sai, nhưng chưa làm bằng nhau chi phí tính toán, lượng tiền huấn luyện hoặc độ phân giải đầu vào. Chỉ có một video validation và một video test, nên kết luận ngoài miền còn hạn chế. Tinh chỉnh nhiều lần trên cùng validation cũng có thể làm thích nghi với chính validation. Những yếu tố này cần được công khai khi diễn giải chênh lệch kết quả.')

chapter('7 Kết quả thực nghiệm và so sánh ba mô hình')
h('7.1 So sánh baseline và cấu hình được chọn')
table(['Mô hình','Val F1 baseline','Val F1 chọn','Test F1 baseline','Test F1 chọn'],[
('CNN','85,74%','89,42%','65,73%','63,80%'),('TrackNetV2','84,30%','84,30%','55,29%','55,29%'),('YOLO11s','94,27%','94,55%','80,57%','75,37%')],[3.2,3.2,3.2,3.2,3.2])
picture(HERE/'figures/08_comparison.png','Hình 12 F1 trên validation và test của baseline và cấu hình được chọn')
para('Đối với cấu hình được chọn trên validation, thứ hạng test F1 là YOLO11s 75,37%, CNN 63,80% và TrackNetV2 55,29%. YOLO hơn CNN 11,57 điểm phần trăm và hơn TrackNetV2 20,08 điểm phần trăm. Trên các pipeline baseline, thứ hạng vẫn là YOLO 80,57%, CNN 65,73% và TrackNetV2 55,29%. [N1, N2]')
para('Fine-tune tăng validation F1 của CNN 3,67 điểm phần trăm nhưng giảm test F1 1,93 điểm; YOLO tăng validation 0,28 điểm nhưng giảm test 5,20 điểm. TrackNet giữ baseline vì không có phương án mới thỏa quy tắc chọn. Như vậy tối ưu tốt hơn trên validation hiện tại chưa bảo đảm cải thiện test. Dữ liệu ít nguồn và độ lệch phân bố là các giả thuyết phù hợp để khảo sát, chưa phải nguyên nhân đã được tách bằng ablation.')
h('7.2 Precision recall và số lỗi trên test')
para('Bảng dưới dùng quy tắc định vị ở mục 6.2. TP, FP và FN có xét bán kính 5 pixel; TN là số frame âm không có phát hiện. Các số đếm này không tạo thành ma trận phân loại 2 × 2 vì một frame sai vị trí đóng góp vào cả FP và FN.')
table(['Cấu hình','TP','FP','FN','TN','Precision','Recall','F1'],[
    (row['label'],*[number(row['point_metrics'][key]) for key in ['tp','fp','fn','tn']],
     *[percent(row['point_metrics'][key]) for key in ['precision','recall','f1']])
    for row in TEST_CONFIGS],[4.3,1.4,1.4,1.4,1.3,2.2,2.2,1.8])
para('CNN có precision cao nhưng recall thấp, phản ánh xu hướng chỉ giữ các phát hiện rất chắc và không định vị đúng nhiều bóng thật. TrackNet sau association thu hồi thêm phát hiện nhưng có 1.112 FP trên test, gồm cả điểm sai vị trí và cảnh báo nhầm trên frame âm. YOLO tạo cân bằng precision–recall tốt hơn hai mạng heatmap trong dữ liệu này. Ngay baseline YOLO tốt nhất trong các pipeline được báo cáo vẫn có 918 FN định vị; mục 7.3 tách số này thành các nguyên nhân cụ thể.')
h('7.3 Ma trận nhầm lẫn trên test của từng mô hình')
para('Hình 13 trình bày ba cấu hình được chọn trên validation: CNN fine-tune epoch 3 dùng raw, TrackNetV2 baseline epoch 4 dùng temporal association và YOLO11s fine-tune epoch 2 dùng temporal association. Cả ba được chấm trên cùng 3.999 frame dương và 674 frame âm. Số trong ô là số frame; phần trăm và màu biểu thị tỷ lệ theo hàng, dùng cùng thang màu 0–100%. [N3, N16]')
picture(HERE/'figures/13_test_confusion_selected.png','Hình 13 Ma trận nhầm lẫn về sự hiện diện trên test của ba cấu hình được chọn')
para('Ô trên trái đếm mọi phát hiện trên frame dương, bao gồm cả điểm sai vị trí. Vì vậy ô này không bằng TP định vị ở mục 7.2. Ví dụ CNN được chọn có 1.994 frame dương được phát hiện, nhưng chỉ 1.917 frame nằm trong bán kính đúng; 77 frame còn lại là lỗi định vị. Tổng mỗi hàng lần lượt bằng 3.999 và 674; tổng mỗi ma trận bằng 4.673.')
h('7.3.1 Phân rã các kết quả định vị trên test',3)
para('Bảng dưới chia mỗi frame vào đúng một trong năm nhóm C, L, M, A và T đã định nghĩa ở mục 6.3. “Không phát hiện” chỉ áp dụng cho frame dương; “Báo nhầm” là có điểm trên frame âm. TrackNetV2 giữ nguyên baseline nên chỉ có một dòng. Các dòng baseline còn lại giúp đối chiếu với kết quả trước fine-tune chung.')
table(['Cấu hình','Đúng vị trí C','Sai vị trí L','Không phát hiện M','Báo nhầm A','Âm đúng T'],[
    (row['label'],*[number(row[key]) for key in ['correct_location','wrong_location','missed_positive','false_alarm','true_negative']])
    for row in TEST_CONFIGS],[4.5,2.3,2.3,2.5,2.2,2.2])
para('Với CNN được chọn, 2.082 FN định vị gồm 2.005 frame dương không có phát hiện và 77 frame có điểm sai vị trí; chỉ 16 frame âm bị báo nhầm. Mô hình ít báo nhầm trên nền nhưng bỏ qua nhiều bóng có thể quan sát. Với TrackNetV2, 1.112 FP gồm 878 lỗi sai vị trí trên frame dương và 234 cảnh báo nhầm trên frame âm. Tỷ lệ phát hiện trên frame dương vì thế có thể cao hơn CNN trong khi point F1 thấp hơn; số điểm xuất ra nhiều hơn chưa bảo đảm định vị đúng.')
para('Với YOLO11s được chọn, 1.260 FN gồm 915 frame không có phát hiện và 345 frame sai vị trí; 530 FP gồm 345 lỗi sai vị trí và 185 cảnh báo nhầm trên frame âm. YOLO baseline có 918 FN, gồm 553 frame không có phát hiện và 365 frame sai vị trí, cùng 203 cảnh báo nhầm trên frame âm. Những số này giải thích cụ thể chênh lệch giữa baseline và cấu hình chọn mà không thay đổi quyết định đã đóng băng trên validation.')
h('7.4 Vai trò của tracking so với detector raw')
table(['Baseline','Raw test F1','Sau tracking','Mức tăng'],[
('CNN','53,41%','65,73%','12,33 điểm phần trăm'),('TrackNetV2','34,41%','55,29%','20,88 điểm phần trăm'),('YOLO11s','59,72%','80,57%','20,85 điểm phần trăm')],[4,4,4,4])
picture(HERE/'figures/09_tracking_precision_recall.png','Hình 14 Hiệu quả hậu xử lý và cân bằng precision recall trên test')
para('Kết quả cho thấy lựa chọn ứng viên theo thời gian đóng góp lớn cho các baseline. YOLO raw validation chọn một tâm từ box có confidence cao nhất, trong khi association có thể chọn một ứng viên khác nhất quán hơn với quỹ đạo. Vì vậy tracking không chỉ là làm mượt cùng một điểm raw và có thể đồng thời tăng precision lẫn recall. Đây là hiệu quả của toàn pipeline detector cộng hậu xử lý, không phải độ chính xác riêng của mạng.')
para('Mức tăng F1 sau tracking không đồng nghĩa mô hình suy luận được vị trí mọi lúc bị che. Cấu hình cuối không nội suy lấp khoảng trống; trạng thái mất dấu được giữ rõ. Các số Kalman của giai đoạn TrackNet trước đây thuộc cấu hình khác, không được trộn vào bảng association chung.')
h('7.5 Tại sao loss và kết quả cuối có thể khác chiều')
para('Loss đo sai lệch theo mục tiêu tối ưu trong từng mạng; point F1 đo đúng tâm qua ngưỡng và bán kính 5 pixel. Một heatmap giảm sai số ở nền vẫn có thể đặt đỉnh sai hoặc giảm confidence ở bóng thật. Một detector có box loss tốt hơn cũng chưa chắc đạt ngưỡng tâm chính xác hơn ở mọi bóng nhỏ. Hơn nữa, checkpoint và tham số association được chọn bằng validation, nên mọi thích nghi quá mức với video validation có thể không giữ được trên test.')
para('CNN fine-tune tăng raw test F1 từ 53,41% lên 63,80%, nhưng pipeline cuối chọn raw, trong khi CNN baseline sau association đạt 65,73%. Vì vậy phát biểu “CNN fine-tune cải thiện detector” có thể đúng theo raw, còn phát biểu “pipeline CNN cuối tốt hơn” không được kết quả hỗ trợ. Báo cáo cần chỉ rõ cấp so sánh để tránh hai nhận xét tưởng như mâu thuẫn.')
h('7.6 Kết luận so sánh theo từng đặc điểm')
table(['Tiêu chí','CNN','TrackNetV2','YOLO11s'],[
('Kết quả trên dữ liệu này','Đứng thứ hai; precision cao, bỏ sót nhiều','Đứng thứ ba; cần cải thiện chọn đỉnh/ứng viên','Đứng đầu cả baseline và cấu hình chọn'),('Dấu hiệu huấn luyện','Overfitting rõ ở epoch 6–8 ban đầu','Loss giảm nhưng point F1 không tăng mãi','Val cls loss dao động; refinement giúp raw val'),('Khả năng tận dụng thời gian','Ba frame, học ngữ cảnh qua kênh','Ba frame và mạng sâu hơn','Mạng nhìn một frame, thời gian ở association'),('Chi phí đầu vào','512 × 288 × 9','512 × 288 × 9','imgsz 1280, pretrained COCO'),('Giới hạn cần khắc phục','Tổng quát hóa và recall','Confidence/đỉnh heatmap, FP sau association','Recall test giảm sau fine-tune, còn bỏ sót')],[3.2,4.2,4.3,4.3])

chapter('8 Hệ thống suy luận và sản phẩm demo')
h('8.1 Luồng chạy từ video đến đầu ra')
picture(HERE/'figures/12_inference.png','Hình 15 Luồng suy luận không sử dụng annotation làm đầu vào')
para('Lệnh demo đọc video, nạp checkpoint native cùng cấu hình đã đóng băng và thực hiện tiền xử lý đúng mô hình. Mạng heatmap dùng kênh cuối của cửa sổ ba frame; hai frame đầu warm-up không có dự đoán. YOLO sinh các box ứng viên, chuyển tâm sang hệ tọa độ tracking và lựa chọn quỹ đạo offline. Kết quả được đổi về kích thước video để vẽ overlay. [N15]')
para('Demo mặc định giữ YOLO baseline trước fine-tune chung, CNN dùng fine-tune epoch 3 và TrackNet dùng epoch 4. Việc giữ pipeline YOLO đã bàn giao trước đó là quyết định về phiên bản ứng dụng; cấu hình YOLO thắng validation trong thí nghiệm chung vẫn được báo cáo nguyên trạng với test F1 75,37%. Không sửa lại người thắng của thí nghiệm bằng test.')
h('8.2 Hiển thị sân và vận động viên')
para('YOLO visualizer dùng một trọng số COCO person riêng để vẽ hai vận động viên. Phần này không được fine-tune cùng mô hình bóng và không thuộc bảng so sánh point F1. Sân được hiệu chỉnh thủ công cho camera video_001/video_005 bằng homography; không có mạng học dự đoán mốc sân trong đồ án. CNN/TrackNet demo hiện hiển thị bóng và sân, chưa bật detector người. [N15]')
para('Tọa độ chân vận động viên có thể chiếu lên mặt phẳng sân. Bóng đang bay không nằm trên mặt phẳng đó, nên chấm bóng trên sân thu nhỏ chỉ là phép chiếu 2D; không diễn giải thành tọa độ 3D, độ cao, tốc độ bóng hay điểm rơi chính xác. Video ở góc camera mới cần hiệu chỉnh riêng.')
picture(ROOT/'docs/figures/examples/yolo_test.jpg','Hình 16 Ví dụ sản phẩm visualizer với bóng vận động viên và sân thu nhỏ')
h('8.3 Tái lập demo')
para('Từ gốc repo, lấy trọng số Git LFS và cài requirements-demo.txt. Đầu vào demo/input.mp4 có 177 frame, không có overlay. Có thể đổi tên model giữa yolo, cnn và tracknet. Dùng --device cpu hoặc --device 0 khi có CUDA. [N15]')
code('git lfs pull\npython -m pip install -r requirements-demo.txt\npython src/demo_tracking.py --list\npython src/demo_tracking.py --model yolo --video demo/input.mp4\n    --camera video_001 --output demo/outputs/yolo.mp4 --device cpu')
para('Ghép lệnh demo thành một dòng khi chạy terminal. Mỗi lần chạy xuất MP4, JSON tổng kết và .points.json. MP4 đầu vào trực tiếp giữ FPS metadata; video dựng từ ảnh dataset dùng 30 fps để trình chiếu, chưa xác minh FPS nguồn.')
h('8.4 Kiểm chứng kỹ thuật và giới hạn sản phẩm')
para('Bản YOLO xuất gọn được đối chiếu 499 tensor với checkpoint gốc và chạy thử video 177 frame không cần annotation. Repo có kiểm thử dữ liệu, scoring, tracking, hình học và recovery. Kiểm tra hiển thị không thay thế chấm độ chính xác; chưa có benchmark FPS chung hoặc bằng chứng xác nhận real-time. [N14, N15]')

chapter('9 Kết luận và hướng phát triển')
h('9.1 Kết quả đạt được')
para('Nhóm đã hoàn thành một quy trình từ dữ liệu nguồn đến sản phẩm video: chuẩn hóa tổ chức video/rally/frame, gán và kiểm tra nhãn, chia tập độc lập theo video, xây hai mạng heatmap và fine-tune YOLO11s, lưu loss và checkpoint, lựa chọn cấu hình bằng validation rồi đánh giá chung trên test. Các quyết định được gắn với log để có thể giải thích và tái kiểm chứng.')
para('Yêu cầu so sánh ba mô hình cho kết luận rõ trong phạm vi thí nghiệm: YOLO11s có chất lượng cao nhất; CNN xếp thứ hai; TrackNetV2 xếp thứ ba. Test F1 của cấu hình chọn bằng validation lần lượt là 75,37%, 63,80% và 55,29%. Pipeline YOLO baseline đã bàn giao đạt 80,57% và tiếp tục được giữ trong demo. Đây là hai thông tin của hai phiên bản pipeline, không phải hai phép đo được tráo đổi cho cùng một cấu hình.')
h('9.2 Bài học từ quá trình thực nghiệm')
para('Thứ nhất, train loss giảm không bảo đảm tốt hơn ngoài dữ liệu train: CNN epoch 6–8 là ví dụ trực tiếp. Thứ hai, validation loss và point F1 có thể chọn khác checkpoint, như TrackNet epoch 4 so với 5. Thứ ba, fine-tune tăng validation chưa đủ chứng minh tổng quát hóa, như CNN và YOLO trên test. Thứ tư, tiền xử lý và quy tắc chấm ảnh hưởng trực tiếp đến kết quả; cần chốt chúng trước khi so sánh.')
para('Số lớp sâu hơn cũng không tự tạo ra ưu thế: TrackNetV2 có nhiều tích chập và tham số hơn CNN nhưng kết quả test thấp hơn trong cấu hình này. YOLO hưởng lợi từ pretrained và đầu vào lớn, vì vậy muốn kết luận về kiến trúc thuần túy cần thí nghiệm cân bằng các yếu tố đó. Các kết luận mạnh hơn dữ liệu hiện có đều cần thí nghiệm bổ sung.')
h('9.3 Hạn chế còn tồn tại')
para('Bộ dữ liệu chỉ có hai video train, một video validation và một video test; số frame lớn không đồng nghĩa số bối cảnh độc lập lớn. Tỷ lệ bóng nhòe giữa train và đánh giá khác nhau đáng kể. Một số lịch sử loss native chỉ còn từng phần. Mô hình còn bỏ sót hoặc chọn nhầm bóng; quỹ đạo chưa liên tục ở mọi tình huống. Phần sân phụ thuộc hiệu chỉnh thủ công, association chạy offline và hệ thống chưa đánh giá tọa độ 3D hay thời gian thực.')
h('9.4 Hướng xử lý tiếp theo theo thứ tự ưu tiên')
table(['Ưu tiên','Hướng thực hiện','Cách kiểm chứng'],[
('1','Bổ sung trận/góc máy độc lập, tăng bóng nhỏ và nhòe; kiểm tra nguồn trùng','Chia theo trận, đánh giá theo video và theo trạng thái'),('2','Chuẩn hóa train/val loss, lưu metric và metadata đầy đủ mỗi epoch','Có history liên tục, provenance dữ liệu và checkpoint tái lập'),('3','Ablation LR, augmentation, sampler và regularization từng yếu tố','Giữ seed/split cố định, so sánh validation rồi test mới'),('4','Early stopping và chọn checkpoint theo metric mục tiêu','Ghi patience/min_delta; không chọn bằng train loss'),('5','Cải thiện confidence và ứng viên của heatmap, khảo sát association','So sánh raw/association, FP/FN theo tình huống'),('6','Đánh giá latency và phát triển tracking causal nếu cần online','Cùng phần cứng, batch 1, tách decode/inference/postprocess')],[1.6,8.0,6.4])
para('Các hướng trên là kế hoạch phát triển. Đồ án hiện tại chưa có bằng chứng đủ để khẳng định thêm dropout, tăng epoch hoặc tăng augmentation đơn lẻ sẽ giải quyết triệt để vấn đề. Mỗi thay đổi cần được đánh giá với giao thức và dữ liệu độc lập phù hợp.')

chapter('Phụ lục A Bảng chỉ dẫn bằng chứng')
para('Các nhãn N trong báo cáo trỏ tới dữ liệu thực nghiệm của repo; các nhãn T trỏ tới tài liệu phương pháp. Các đường dẫn tương đối được tính từ thư mục gốc tennis-ball-tracking. Bảng này giúp đối chiếu số liệu và sửa báo cáo khi có kết quả mới.')
internal=[
('N1','log/phase3/comparison.csv','F1 baseline/chọn, precision, recall và FP/FN test'),
('N2','log/phase3/summary.json; experiments/phase3_colab/RESULTS.md','Tổng kết phép so sánh cuối và giới hạn'),
('N3','log/phase3/frozen_selection.json','Nguyên tắc chọn validation và checkpoint đóng băng'),
('N4','model/trained_heatmap_models.py','Kiến trúc đúng checkpoint, thứ tự lớp và head'),
('N5','log/baselines/tracknetv2_run_01/history.json; config.json; eval_cv2/summary.json','Focal loss, cấu hình và point F1 đã sửa tiền xử lý'),
('N6','log/phase3/training_history/; experiments/phase3_colab/train_heatmaps.py; heatmap_data.py','Config/history fine-tune, augmentation và AMP'),
('N7','log/baselines/cnn_run_01/loss_history.csv; history_from_last_checkpoint.json; validation_checkpoint_comparison.csv','CNN đủ tám epoch và so sánh checkpoint'),
('N8','log/baselines/yolo_run_01/; log/phase3/training_history/logs/52c694e5cb15459d92d95799a53e37f4.log','YOLO losses, refinement, model summary và môi trường'),
('N9','log/nhat_ky_cnn_2026-11-18.md; log/nhat_ky_cnn_2026-11-20.md; docs/project_history.md; log/baselines/cnn_run_02_aug_ft05/','Lịch sử CNN, dừng thủ công và thử augmentation'),
('N10','docs/data_preparation.docx','Quy trình nguồn video, FFmpeg, CVAT và xuất nhãn'),
('N11','log/data_audit/annotation_repairs/validation.json; repair_log.json','Thống kê nhãn sau rà soát và sửa cấu trúc'),
('N12','data/split_manifest.json; data/split_rallies.csv; data/README.md','Chia tập hiện hành, frame và rally'),
('N13','src/tennis_visualizer/prepare_yolo_dataset.py; yolo_point_metrics.py; temporal_ball_tracker.py','Mask chung, scoring và association'),
('N14','tests/test_phase3_recovery.py; tests/test_visualizer_components.py; log/verification/','Kiểm thử và bằng chứng kiểm chứng'),
('N15','demo/README.md; src/demo_tracking.py; docs/tennis_visualizer_results.md','Luồng demo, hiển thị và giới hạn sân'),
('N16','docs/bao_cao/tables/test_confusion.json; test_error_breakdown.csv; log/phase3/reports/test/; log/baselines/yolo_run_01/reports/test_scored_points.csv','Đếm lại từng frame từ dự đoán đã đóng băng và nhãn cùng mask test chung; ma trận sự hiện diện và lỗi định vị')]
for label,path,detail in internal:
    p=para(f'[{label}] {detail}.',True);p.paragraph_format.keep_with_next=True;p.paragraph_format.space_after=Pt(2)
    for r in p.runs:r.font.size=Pt(11.5)
    p=para(path);p.alignment=WD_ALIGN_PARAGRAPH.LEFT;p.paragraph_format.line_spacing=1.0;p.paragraph_format.space_after=Pt(6)
    for r in p.runs:r.font.size=Pt(9.5)

chapter('Phụ lục B Kiểm tra số liệu và tái tạo biểu đồ')
para('Các biểu đồ trong báo cáo được sinh từ dữ liệu thật bằng docs/bao_cao/build_figures.py. Bảng CSV và các đại lượng dẫn xuất nằm trong docs/bao_cao/tables/. File build_report.py tạo tài liệu Word với ảnh nhúng, bảng và văn bản có thể chỉnh sửa. Không cần train lại mô hình để tái tạo các biểu đồ từ log đã lưu.')
para('Đối chiếu nhanh: CNN epoch 5 là val loss nhỏ nhất trong tám epoch; train giảm 25,69% và val tăng 41,36% từ epoch 5 đến 8. TP + FN trên test của mọi cấu hình chính bằng 3.999. F1 phải được tính lại từ TP, FP, FN bằng cùng công thức. Không cộng các con số FP/FN thành số frame bị sai vì một frame sai vị trí có thể đóng góp vào cả hai.')
para('Các bảng chính dùng giao thức Phase 3; bảng loss và diễn biến checkpoint có ghi nguồn lượt tương ứng. Các đường loss của YOLO được trình bày theo từng thành phần, không dùng để xếp hạng trực tiếp với weighted BCE hay focal loss. Các hệ số tương quan chỉ mô tả số epoch đã có, không thay cho phân tích overfitting hoặc kiểm định thống kê.')
h('B.1 Các lệnh kiểm chứng dự án')
code('python src/verify_tracking_artifacts.py\npython -X utf8 -m unittest discover -s tests -v\npython docs/bao_cao/build_figures.py\npython docs/bao_cao/build_report.py')
para('Các lệnh chạy bằng môi trường có đúng dependency của dự án hoặc môi trường tạo báo cáo. Các lần kiểm chứng artifact có thể cần tải đầy đủ trọng số Git LFS. Việc tạo báo cáo hiện tại chỉ đọc log, không huấn luyện lại hoặc ghi đè dữ liệu thí nghiệm.')
h('B.2 Ma trận nhầm lẫn của các baseline')
para('Hình 17 dùng cùng quy tắc, thứ tự hàng cột và thang màu với Hình 13. CNN và YOLO là các baseline trước fine-tune chung; TrackNetV2 giống cấu hình được chọn vì không có phương án mới đủ điều kiện thay thế. Mỗi ma trận vẫn có tổng 4.673 frame. Bảng phân rã ở mục 7.3.1 cung cấp số lỗi vị trí tương ứng. [N16]')
picture(HERE/'figures/14_test_confusion_baseline.png','Hình 17 Ma trận nhầm lẫn về sự hiện diện trên test của các baseline')
para('Có thể tái tạo riêng hai hình ma trận và bảng đếm bằng python docs/bao_cao/build_test_confusion.py. Script dùng nhãn và mask trong test_scored_points.csv, ghép với test_tracking_points.json theo video, rally và frame_id, rồi đối chiếu lại toàn bộ chỉ số với test_tracking_metrics.json của từng cấu hình. Hai tệp dẫn xuất test_confusion.json và test_error_breakdown.csv được lưu trong docs/bao_cao/tables/.')
h('B.3 Danh mục hình')
for n,text in enumerate(['Quy trình end-to-end','Ví dụ frame gán nhãn','Phân bố trạng thái dữ liệu','Ví dụ heatmap','CNN train và validation loss','Khoảng cách loss của CNN','TrackNetV2 loss và point F1','Các thành phần loss YOLO','YOLO refinement và loss fine-tune còn lưu','Tương quan train và validation loss','Fine-tune heatmap loss và F1','So sánh baseline với cấu hình chọn','Ma trận nhầm lẫn trên test của cấu hình được chọn','Đóng góp tracking và precision recall','Luồng suy luận','Sản phẩm visualizer','Ma trận nhầm lẫn trên test của baseline'],1):
    p=para(f'Hình {n}  {text}');p.paragraph_format.space_after=Pt(2);p.paragraph_format.line_spacing=1
    for r in p.runs:r.font.size=Pt(11)

chapter('Tài liệu tham khảo')
references=[
('[T1]','Huang Y C và cộng sự. TrackNet A Deep Learning Network for Tracking High speed and Tiny Objects in Sports Applications. 2019.','https://arxiv.org/abs/1907.03698'),
('[T2]','Ultralytics. Tài liệu YOLO11 và cấu trúc mạng. Tra cứu ngày 26/11/2026.','https://docs.ultralytics.com/models/yolo11/'),
('[T3]','PyTorch. BCEWithLogitsLoss. Tra cứu ngày 26/11/2026.','https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html'),
('[T4]','Lin T Y và cộng sự. Focal Loss for Dense Object Detection. ICCV 2017.','https://arxiv.org/abs/1708.02002')]
for label,text,url in references:para(label+' '+text);p=para(url);p.paragraph_format.space_after=Pt(12)
para('Nguồn số liệu thực nghiệm là các tệp nội bộ đã liệt kê tại Phụ lục A. Các kết quả của tài liệu tham khảo không được thay thế cho kết quả đo của đồ án.')

DEST=HERE/'Bao_cao_Thị_giác_máy_tính_Tennis_Ball_Tracking.docx'
for style in DOC.styles:
    for border in list(style.element.findall('.//'+qn('w:pBdr'))):border.getparent().remove(border)
for border in list(DOC.element.findall('.//'+qn('w:pBdr'))):border.getparent().remove(border)
DOC.save(DEST)
print(DEST)
print('Paragraphs:',len(DOC.paragraphs),'Tables:',len(DOC.tables),'Images:',len(DOC.inline_shapes))
