"""
Generate synthetic Turkish news dataset for demonstration.

Creates a CSV file with Turkish text samples across 7 news categories.
"""

import pandas as pd
import random

random.seed(42)

CATEGORIES = {
    'Ekonomi': [
        'Merkez Bankası faiz oranlarını sabit tutma kararı aldı. Piyasalar bu karara olumlu tepki verdi.',
        'Dış ticaret açığı geçen aya göre yüzde on iki azaldı. İhracat rakamları beklentilerin üzerinde geldi.',
        'Borsa İstanbul endeksi güçlü alımlarla yükselişe geçti. Bankacılık sektörü hisseleri yüzde beş değer kazandı.',
        'Enflasyon verileri açıklandı. Tüketici fiyat endeksi aylık bazda yüzde iki artış gösterdi.',
        'Türk lirası dolar karşısında değer kazandı. Ekonomistler bu trendin devam edeceğini öngörüyor.',
        'Sanayi üretimi yıllık bazda yüzde sekiz artış gösterdi. Otomotiv sektörü üretimde lider oldu.',
        'Küresel petrol fiyatları düşüşe geçti. Enerji maliyetlerindeki gerileme ekonomiye olumlu yansıyacak.',
        'Girişimcilik ekosistemi büyümeye devam ediyor. Teknoloji yatırımları rekor seviyeye ulaştı.',
        'Tarım sektöründe verimlilik artışı gözlemlendi. Buğday üretimi geçen yılı aştı.',
        'Turizm gelirleri geçen yılın aynı dönemine göre yüzde yirmi beş arttı.',
        'Konut satışlarında ciddi artış yaşandı. İpotekli satışlar genel satışların yüzde otuzunu oluşturuyor.',
        'Uluslararası kredi derecelendirme kuruluşu ülke notunu yükseltti.',
        'İstanbul finans merkezi projesinde önemli ilerleme kaydedildi.',
        'Cari açık rakamları beklentilerin altında geldi. Ekonomistler bu durumu olumlu değerlendiriyor.',
        'Altın fiyatları yeni rekor kırdı. Yatırımcılar güvenli liman arayışında altına yöneliyor.',
    ],
    'Spor': [
        'Galatasaray deplasmanda kazandı. Takım liderliğini sürdürmeye devam ediyor.',
        'Fenerbahçe yeni transferini açıkladı. Brezilyalı forvet oyuncusu üç yıllık sözleşme imzaladı.',
        'Milli takım Avrupa Şampiyonası elemelerinde rakibini mağlup etti.',
        'Beşiktaş ligde üst üste dördüncü galibiyetini aldı. Teknik direktör performanstan memnun.',
        'Trabzonspor altyapıdan yetişen genç oyuncuyla profesyonel sözleşme imzaladı.',
        'Basketbol milli takımı dünya sıralamasında üç basamak yükseldi.',
        'Türk tenisçi uluslararası turnuvada çeyrek finale yükseldi.',
        'Voleybol süper liginde final serisi başladı. İlk maç nefes kesti.',
        'Olimpiyat hazırlıkları kapsamında sporcular kampa girdi.',
        'Süper Lig puan durumunda kritik maçlar hafta sonunda oynanacak.',
        'Güreşte dünya şampiyonasında altın madalya kazanıldı. Milli sporcu tarihe geçti.',
        'Atletizmde yeni Türkiye rekoru kırıldı. Sporcu dünya listesine girdi.',
        'Formula yarışlarında Türk pilot ilk kez podyuma çıktı.',
        'Yüzme federasyonu yeni antrenman merkezini hizmete açtı.',
        'Boks şampiyonasında Türk sporcu dünya kemeri için dövüşecek.',
    ],
    'Siyaset': [
        'Cumhurbaşkanı uluslararası zirvede önemli temaslar gerçekleştirdi.',
        'Meclis yeni yasa tasarısını görüşmek üzere toplandı. Komisyon çalışmaları sürüyor.',
        'Dışişleri Bakanı komşu ülke mevkidaşıyla ikili görüşme yaptı.',
        'Yerel seçimler öncesi partiler seçim stratejilerini belirlemeye başladı.',
        'Hükümet yeni ekonomi paketini açıkladı. Paket kapsamında vergi düzenlemeleri yapılacak.',
        'Muhalefet partisi genel kurulda yeni dönem hedeflerini açıkladı.',
        'Avrupa Birliği ile müzakere sürecinde yeni bir fasıl açıldı.',
        'Belediye başkanları toplantısında şehirlerarası iş birliği protokolü imzalandı.',
        'Savunma sanayii alanında yeni iş birliği anlaşmaları yapıldı.',
        'Dijital dönüşüm stratejisi kapsamında kamu kurumlarında yenilikler uygulanacak.',
        'Mecliste bütçe görüşmeleri başladı. Eğitim bütçesi artırıldı.',
        'Cumhurbaşkanlığı kabinesinde değişiklik yapıldı. İki yeni bakan atandı.',
        'Terörle mücadele kapsamında uluslararası iş birliği güçlendirildi.',
        'Anayasa değişikliği teklifi komisyonda ele alınmaya başlandı.',
        'Diplomatik alanda bölgesel barış girişimleri yoğunlaştı.',
    ],
    'Teknoloji': [
        'Yapay zeka destekli yeni arama motoru Türkçe dil desteğiyle hizmete girdi.',
        'Yerli otomobil üretiminde önemli bir aşama kaydedildi. Seri üretime geçildi.',
        'Siber güvenlik alanında yeni tehditler tespit edildi. Uzmanlar uyarıyor.',
        'Beş G altyapısı büyükşehirlerde yaygınlaşmaya devam ediyor.',
        'Türk yazılım şirketi uluslararası pazarda büyük bir anlaşma imzaladı.',
        'Uzay programı kapsamında yeni uydu fırlatma tarihi açıklandı.',
        'Blockchain teknolojisi bankacılık sektöründe yaygınlaşıyor.',
        'Akıllı şehir uygulamaları pilot bölgelerde test ediliyor.',
        'Robotik cerrahi alanında Türk araştırmacılar öncü çalışmalar yürütüyor.',
        'Kuantum bilgisayar araştırmalarında yeni bir adım atıldı.',
        'Elektrikli araç şarj istasyonu ağı genişletiliyor. Yıl sonuna kadar bin yeni istasyon planlanıyor.',
        'Bulut bilişim pazarı hızla büyüyor. Yerli firmalar pazar payını artırıyor.',
        'Artırılmış gerçeklik uygulamaları eğitim sektöründe kullanılmaya başlandı.',
        'Otonom araç testleri kamuya açık yollarda gerçekleştiriliyor.',
        'Biyoteknoloji alanında yerli ilaç geliştirme çalışmaları hız kazandı.',
    ],
    'Sağlık': [
        'Sağlık Bakanlığı yeni aşı kampanyasını başlattı. Hedef nüfusun yüzde sekseni.',
        'Kanser tedavisinde umut veren yeni bir yöntem geliştirildi.',
        'Organ nakli bekleyen hasta sayısı azalmaya devam ediyor.',
        'Akıl sağlığı hizmetlerinde yeni düzenlemeler yapıldı. Psikolog sayısı artırılacak.',
        'Salgın hastalıklara karşı erken uyarı sistemi geliştirildi.',
        'Tıp fakültesi öğrenci kontenjanları artırıldı. Hekim açığı kapatılmaya çalışılıyor.',
        'Genetik hastalıkların teşhisinde yapay zeka kullanımı yaygınlaşıyor.',
        'Şehir hastaneleri sağlık turizminde öne çıkmaya başladı.',
        'Obezite ile mücadele kapsamında okullarda beslenme programı başlatıldı.',
        'Diş sağlığı taramalarında erken teşhis oranları yükseldi.',
        'Diyabet hastalarına yönelik yeni bir ilaç onay aldı.',
        'Fizik tedavi merkezlerinde robot destekli rehabilitasyon uygulanıyor.',
        'Uzaktan sağlık hizmetleri kırsal bölgelerde erişimi kolaylaştırıyor.',
        'Alerji mevsiminde hasta sayısı arttı. Uzmanlar önlem alınmasını öneriyor.',
        'Koroner bypass ameliyatlarında minimal invaziv teknikler yaygınlaşıyor.',
    ],
    'Kültür-Sanat': [
        'İstanbul Film Festivali bu yıl rekor katılım ile başladı.',
        'Ünlü yazar yeni romanını okurlarıyla buluşturdu. Kitap ilk hafta çok sattı.',
        'Müzede açılan sergi büyük ilgi gördü. Ziyaretçi sayısı beklentilerin üzerinde.',
        'Devlet Tiyatroları yeni sezon programını açıkladı.',
        'Uluslararası müzik festivali dünya çapında sanatçıları ağırlayacak.',
        'Restorasyon çalışmaları tamamlanan tarihi cami ziyarete açıldı.',
        'Türk sineması uluslararası festivallerde ödül almaya devam ediyor.',
        'Geleneksel el sanatları sergisi yurt dışında tanıtıldı.',
        'Opera ve bale sezonu görkemli bir gala ile açıldı.',
        'Dijital sanat alanında Türk sanatçılar uluslararası arenada öne çıkıyor.',
        'Edebiyat ödülleri sahiplerini buldu. Genç yazarlar dikkat çekti.',
        'Arkeolojik kazılarda önemli buluntulara ulaşıldı.',
        'Sokak sanatı festivali şehrin farklı noktalarında gerçekleştirildi.',
        'Fotoğraf yarışmasına binlerce eser başvurdu. Jüri değerlendirmesi sürüyor.',
        'Halk müziği konserleri Anadolu turnesine çıkıyor.',
    ],
    'Eğitim': [
        'Üniversite sınavında değişiklik yapıldı. Yeni sistem gelecek yıl uygulanacak.',
        'Milli Eğitim Bakanlığı müfredat güncelleme çalışmalarını tamamladı.',
        'Okullarda yapay zeka eğitimi müfredata eklendi.',
        'Uzaktan eğitim platformları öğrenci sayısında rekor kırdı.',
        'Mesleki eğitim merkezleri sanayiyle iş birliği protokolü imzaladı.',
        'Öğretmen atama sonuçları açıklandı. Otuz bin yeni öğretmen göreve başlayacak.',
        'Bilim olimpiyatlarında Türk öğrenciler altın madalya kazandı.',
        'Okul öncesi eğitimde okullaşma oranı yüzde doksana ulaştı.',
        'Dijital okuryazarlık programı tüm okullarda zorunlu hale geldi.',
        'Erasmus programına katılan öğrenci sayısı artmaya devam ediyor.',
        'Kodlama eğitimi ilkokul seviyesinde başlatıldı. Pilot uygulama yirmi ilde sürüyor.',
        'Fen lisesi kontenjanları artırıldı. Başvurular yoğun ilgi gördü.',
        'Yurt dışı burslar için başvurular başladı. Yüzlerce öğrenci faydalanacak.',
        'Özel eğitim alanında yeni destek programları hayata geçirildi.',
        'Kütüphane sayısı son beş yılda iki katına çıktı.',
    ],
}


def generate_dataset(output_path: str = 'data/turkish_news.csv'):
    """Generate and save the synthetic dataset."""
    rows = []
    for category, texts in CATEGORIES.items():
        for text in texts:
            rows.append({'text': text, 'category': category})

    df = pd.DataFrame(rows)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df.to_csv(output_path, index=False, encoding='utf-8')
    print(f'Dataset saved: {len(df)} samples, {df["category"].nunique()} categories')
    print(df['category'].value_counts())
    return df


if __name__ == '__main__':
    generate_dataset()
