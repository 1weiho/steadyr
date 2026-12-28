//! A small MP4 writer: one H.264 track plus an optional audio track copied
//! from a file that FFmpeg encoded. The index goes first, in space reserved
//! before the first frame, so no second pass over the data is needed.

use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

use anyhow::{Context, Result, ensure};

use super::h264::Color;

const MOVIE_SCALE: u64 = 1000;

fn atom(kind: &[u8; 4], parts: &[&[u8]]) -> Vec<u8> {
    let size = 8 + parts.iter().map(|p| p.len()).sum::<usize>();
    let mut out = Vec::with_capacity(size);
    out.extend((size as u32).to_be_bytes());
    out.extend(kind);
    for part in parts {
        out.extend_from_slice(part);
    }
    out
}

fn words(values: impl IntoIterator<Item = u32>) -> Vec<u8> {
    values.into_iter().flat_map(u32::to_be_bytes).collect()
}

fn offsets(values: &[u64]) -> Vec<u8> {
    let mut out = words([0, values.len() as u32]);
    out.extend(values.iter().flat_map(|v| v.to_be_bytes()));
    atom(b"co64", &[&out])
}

/// Splits a box payload into its children.
fn children(mut data: &[u8]) -> Result<Vec<([u8; 4], &[u8])>> {
    let mut out = Vec::new();
    while data.len() >= 8 {
        let mut size = u32::from_be_bytes(data[..4].try_into()?) as usize;
        let mut header = 8;
        if size == 1 {
            size = u64::from_be_bytes(data.get(8..16).context("bad box")?.try_into()?) as usize;
            header = 16;
        } else if size == 0 {
            size = data.len();
        }
        ensure!(size >= header && size <= data.len(), "bad box size");
        out.push((data[4..8].try_into()?, &data[header..size]));
        data = &data[size..];
    }
    Ok(out)
}

fn child<'a>(data: &'a [u8], kind: &[u8; 4]) -> Result<&'a [u8]> {
    children(data)?
        .into_iter()
        .find(|(k, _)| k == kind)
        .map(|(_, d)| d)
        .with_context(|| format!("missing {} box", String::from_utf8_lossy(kind)))
}

fn table(data: &[u8], skip: usize) -> Vec<u32> {
    data.get(skip..)
        .unwrap_or_default()
        .as_chunks()
        .0
        .iter()
        .map(|b| u32::from_be_bytes(*b))
        .collect()
}

/// An encoded audio track taken out of its own MP4 file.
pub struct Audio {
    track: Vec<u8>,
    data: Vec<u8>,
    sizes: Vec<u32>,
    /// Presentation time at which each packet ends, in seconds.
    ends: Vec<f64>,
    duration: u64,
}

impl Audio {
    pub fn read(path: &Path) -> Result<Self> {
        let file = std::fs::read(path)?;
        let movie = child(&file, b"moov")?;
        let track = child(movie, b"trak")?;
        let media = child(track, b"mdia")?;
        let scale = f64::from(table(child(media, b"mdhd")?, 12)[0]);
        let tables = child(child(media, b"minf")?, b"stbl")?;
        let sizes_box = child(tables, b"stsz")?;
        let header = table(sizes_box, 4);
        let sizes = if header[0] == 0 {
            header[2..].to_vec()
        } else {
            vec![header[0]; header[1] as usize]
        };
        let mut clock = 0.0;
        let mut ends = Vec::with_capacity(sizes.len());
        for run in table(child(tables, b"stts")?, 8).as_chunks::<2>().0 {
            for _ in 0..run[0] {
                clock += f64::from(run[1]) / scale;
                ends.push(clock);
            }
        }
        ensure!(ends.len() == sizes.len(), "inconsistent audio index");

        // Flatten the chunks so that they can be interleaved with the video.
        let starts: Vec<u64> = match child(tables, b"stco") {
            Ok(data) => table(data, 8).into_iter().map(u64::from).collect(),
            Err(_) => child(tables, b"co64")?[8..]
                .as_chunks()
                .0
                .iter()
                .map(|b| u64::from_be_bytes(*b))
                .collect(),
        };
        let runs = table(child(tables, b"stsc")?, 8);
        let mut data = Vec::new();
        let (mut packet, mut run) = (0, 0);
        for (i, &start) in starts.iter().enumerate() {
            while runs.get(3 * run + 3).is_some_and(|&n| n as usize <= i + 1) {
                run += 1;
            }
            let count = *runs.get(3 * run + 1).context("bad audio chunks")? as usize;
            let packets = sizes
                .get(packet..packet + count)
                .context("bad audio chunks")?;
            let size: usize = packets.iter().map(|&n| n as usize).sum();
            let start = start as usize;
            data.extend_from_slice(file.get(start..start + size).context("truncated audio")?);
            packet += count;
        }
        ensure!(packet == sizes.len(), "bad audio chunks");
        let head = child(track, b"tkhd")?;
        let duration = if head[0] == 1 {
            u64::from_be_bytes(head[28..36].try_into()?)
        } else {
            table(head, 20)[0].into()
        };
        ensure!(
            u64::from(table(child(movie, b"mvhd")?, 12)[0]) == MOVIE_SCALE,
            "unexpected movie time scale"
        );
        Ok(Self {
            track: track.to_vec(),
            data,
            sizes,
            ends,
            duration,
        })
    }

    /// The track with new chunk tables and the second track id.
    fn track(&self, chunks: &[(u64, u32)]) -> Result<Vec<u8>> {
        fn rebuild(data: &[u8], path: &[[u8; 4]], tables: &[u8]) -> Result<Vec<u8>> {
            let mut out = Vec::new();
            for (kind, body) in children(data)? {
                match &kind {
                    k if path.first() == Some(k) => {
                        out.extend(atom(k, &[&rebuild(body, &path[1..], tables)?]));
                    }
                    b"stco" | b"co64" | b"stsc" => {}
                    b"tkhd" => {
                        let mut body = body.to_vec();
                        let at = if body[0] == 1 { 20 } else { 12 };
                        body[at..at + 4].copy_from_slice(&2u32.to_be_bytes());
                        out.extend(atom(b"tkhd", &[&body]));
                    }
                    k => out.extend(atom(k, &[body])),
                }
            }
            if path.is_empty() {
                out.extend_from_slice(tables);
            }
            Ok(out)
        }
        let runs = chunks
            .iter()
            .enumerate()
            .flat_map(|(i, &(_, n))| [i as u32 + 1, n, 1]);
        let mut runs_box = words([0, chunks.len() as u32]);
        runs_box.extend(words(runs));
        let mut tables = atom(b"stsc", &[&runs_box]);
        tables.extend(offsets(&chunks.iter().map(|c| c.0).collect::<Vec<_>>()));
        let body = rebuild(&self.track, &[*b"mdia", *b"minf", *b"stbl"], &tables)?;
        Ok(atom(b"trak", &[&body]))
    }
}

pub struct Video {
    pub width: usize,
    pub height: usize,
    pub rate: (u32, u32),
    pub color: Color,
}

pub struct Writer {
    file: BufWriter<File>,
    video: Video,
    audio: Option<Audio>,
    per_chunk: usize,
    reserved: u64,
    position: u64,
    sizes: Vec<u32>,
    keys: Vec<u32>,
    chunks: Vec<u64>,
    audio_chunks: Vec<(u64, u32)>,
    audio_sent: (usize, usize),
    /// State before each frame.
    marks: Vec<Mark>,
}

struct Mark {
    position: u64,
    chunks: usize,
    audio_chunks: usize,
    audio_sent: (usize, usize),
}

impl Writer {
    pub fn create(path: &Path, video: Video, audio: Option<Audio>, frames: usize) -> Result<Self> {
        let per_chunk = (video.rate.0.div_ceil(video.rate.1) as usize).max(1);
        // Tables dominate the index: sizes, key frames, and chunk offsets.
        let chunks = frames.div_ceil(per_chunk) + 1;
        let audio_size = audio.as_ref().map_or(0, |a| a.track.len() + 20 * chunks);
        let reserved = (4096 + 8 * frames + 8 * chunks + audio_size) as u64;
        let mut writer = Self {
            file: BufWriter::with_capacity(1 << 20, File::options().write(true).open(path)?),
            video,
            audio,
            per_chunk,
            reserved,
            position: 0,
            sizes: Vec::with_capacity(frames),
            keys: Vec::new(),
            chunks: Vec::new(),
            audio_chunks: Vec::new(),
            audio_sent: (0, 0),
            marks: Vec::with_capacity(frames),
        };
        let brand = atom(b"ftyp", &[b"isom\0\0\x02\0isomiso2avc1mp41"]);
        writer.file.write_all(&brand)?;
        writer.position = brand.len() as u64;
        writer.reserved += writer.position;
        writer.file.seek(SeekFrom::Start(writer.reserved + 16))?;
        writer.position = writer.reserved + 16;
        Ok(writer)
    }

    pub fn bits_per_second(&self) -> f64 {
        let bytes: f64 = self.sizes.iter().map(|&n| f64::from(n)).sum();
        let seconds =
            self.sizes.len() as f64 * f64::from(self.video.rate.1) / f64::from(self.video.rate.0);
        8.0 * bytes / seconds.max(1e-9)
    }

    /// Forgets the frames from number `count` on.
    pub fn rewind(&mut self, count: usize) -> Result<()> {
        let Some(mark) = self.marks.get(count) else {
            return Ok(());
        };
        self.position = mark.position;
        self.chunks.truncate(mark.chunks);
        self.audio_chunks.truncate(mark.audio_chunks);
        self.audio_sent = mark.audio_sent;
        self.sizes.truncate(count);
        self.keys.retain(|&key| key as usize <= count);
        self.marks.truncate(count);
        self.file.seek(SeekFrom::Start(self.position))?;
        Ok(())
    }

    pub fn frame(&mut self, data: &[u8], key: bool) -> Result<()> {
        self.marks.push(Mark {
            position: self.position,
            chunks: self.chunks.len(),
            audio_chunks: self.audio_chunks.len(),
            audio_sent: self.audio_sent,
        });
        if self.sizes.len().is_multiple_of(self.per_chunk) {
            let seconds = self.sizes.len() as f64 * f64::from(self.video.rate.1)
                / f64::from(self.video.rate.0);
            self.send_audio(seconds + 1.0)?;
            self.chunks.push(self.position);
        }
        self.file.write_all(data)?;
        self.position += data.len() as u64;
        self.sizes.push(data.len() as u32);
        if key {
            self.keys.push(self.sizes.len() as u32);
        }
        Ok(())
    }

    fn send_audio(&mut self, until: f64) -> Result<()> {
        let Some(audio) = &self.audio else {
            return Ok(());
        };
        let (first, start) = self.audio_sent;
        let last = first + audio.ends[first..].partition_point(|&end| end <= until);
        if last == first {
            return Ok(());
        }
        let size: usize = audio.sizes[first..last].iter().map(|&n| n as usize).sum();
        self.file.write_all(&audio.data[start..start + size])?;
        self.audio_chunks
            .push((self.position, (last - first) as u32));
        self.position += size as u64;
        self.audio_sent = (last, start + size);
        Ok(())
    }

    pub fn finish(mut self, sequence: &[u8], picture: &[u8]) -> Result<()> {
        self.send_audio(f64::INFINITY)?;
        let index = self.index(sequence, picture)?;
        let start = self.reserved - self.reserved_size();
        let free = self
            .reserved_size()
            .checked_sub(index.len() as u64 + 8)
            .context("index does not fit its reserved space")?;
        self.file.seek(SeekFrom::Start(start))?;
        self.file.write_all(&index)?;
        self.file.write_all(&(free as u32 + 8).to_be_bytes())?;
        self.file.write_all(b"free")?;
        self.file.seek(SeekFrom::Start(self.reserved))?;
        self.file.write_all(&1u32.to_be_bytes())?;
        self.file.write_all(b"mdat")?;
        self.file
            .write_all(&(self.position - self.reserved).to_be_bytes())?;
        self.file.flush()?;
        // A rewind may have left the file longer than its contents.
        self.file.get_ref().set_len(self.position)?;
        Ok(())
    }

    fn reserved_size(&self) -> u64 {
        self.reserved - 32 // the file type box
    }

    fn index(&self, sequence: &[u8], picture: &[u8]) -> Result<Vec<u8>> {
        let count = self.sizes.len() as u32;
        // Keep the exact frame rate, with ticks fine enough for other tools.
        let factor = (10_000 / self.video.rate.0).max(1);
        let (scale, tick) = (self.video.rate.0 * factor, self.video.rate.1 * factor);
        let length = u64::from(count) * u64::from(tick);
        let duration = (length * MOVIE_SCALE).div_ceil(scale.into()) as u32;
        let (w, h) = (self.video.width as u32, self.video.height as u32);
        const UNITY: [u32; 9] = [0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x4000_0000];

        let longest = self
            .audio
            .as_ref()
            .map_or(0, |a| a.duration as u32)
            .max(duration);
        let mut movie = words([
            0,
            0,
            0,
            MOVIE_SCALE as u32,
            longest,
            0x10000,
            0x0100_0000,
            0,
            0,
        ]);
        movie.extend(words(UNITY));
        movie.extend(words([0, 0, 0, 0, 0, 0, 3]));

        let mut head = words([3, 0, 0, 1, 0, duration, 0, 0, 0, 0]);
        head.extend(words(UNITY));
        head.extend(words([w << 16, h << 16]));

        let mut media = words([1 << 24]);
        media.extend([0; 16]);
        media.extend(words([scale]));
        media.extend(length.to_be_bytes());
        media.extend([0x55, 0xc4, 0, 0]);
        let mut handler = words([0, 0]);
        handler.extend(b"vide");
        handler.extend([0; 12]);
        handler.extend(b"VideoHandler\0");

        let mut config = vec![1, sequence[1], sequence[2], sequence[3], 0xff, 0xe1];
        config.extend((sequence.len() as u16).to_be_bytes());
        config.extend(sequence);
        config.push(1);
        config.extend((picture.len() as u16).to_be_bytes());
        config.extend(picture);
        let color = self.video.color;
        let mut tags = b"nclx".to_vec();
        for value in [color.primaries, color.transfer, color.matrix] {
            tags.extend([0, value]);
        }
        tags.push(0);
        let mut entry = vec![0, 0, 0, 0, 0, 0, 0, 1];
        entry.extend([0; 16]);
        entry.extend((w as u16).to_be_bytes());
        entry.extend((h as u16).to_be_bytes());
        entry.extend(words([0x0048_0000, 0x0048_0000, 0]));
        entry.extend([0, 1]);
        entry.extend([0; 32]);
        entry.extend([0, 24, 0xff, 0xff]);
        entry.extend(atom(b"avcC", &[&config]));
        entry.extend(atom(b"colr", &[&tags]));

        let mut runs = vec![[1, self.per_chunk as u32, 1]];
        let rest = count % self.per_chunk as u32;
        if rest != 0 {
            let last = [self.chunks.len() as u32, rest, 1];
            if self.chunks.len() == 1 {
                runs[0] = last;
            } else {
                runs.push(last);
            }
        }
        let list = |values: &[u32]| words([0, values.len() as u32].iter().chain(values).copied());
        let mut runs_box = words([0, runs.len() as u32]);
        runs_box.extend(words(runs.into_iter().flatten()));
        let tables = atom(
            b"stbl",
            &[
                &atom(b"stsd", &[&words([0, 1]), &atom(b"avc1", &[&entry])]),
                &atom(b"stts", &[&words([0, 1, count, tick])]),
                &atom(b"stss", &[&list(&self.keys)]),
                &atom(b"stsc", &[&runs_box]),
                &atom(b"stsz", &[&words([0]), &list(&self.sizes)]),
                &offsets(&self.chunks),
            ],
        );
        let reference = atom(b"url ", &[&words([1])]);
        let track = atom(
            b"trak",
            &[
                &atom(b"tkhd", &[&head]),
                &atom(
                    b"mdia",
                    &[
                        &atom(b"mdhd", &[&media]),
                        &atom(b"hdlr", &[&handler]),
                        &atom(
                            b"minf",
                            &[
                                &atom(b"vmhd", &[&words([1, 0, 0])]),
                                &atom(b"dinf", &[&atom(b"dref", &[&words([0, 1]), &reference])]),
                                &tables,
                            ],
                        ),
                    ],
                ),
            ],
        );
        let audio = match &self.audio {
            Some(audio) => audio.track(&self.audio_chunks)?,
            None => Vec::new(),
        };
        Ok(atom(b"moov", &[&atom(b"mvhd", &[&movie]), &track, &audio]))
    }
}
